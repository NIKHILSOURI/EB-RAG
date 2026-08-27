"""Build dense + rerank pipeline from config (shared by CLI and experiments)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qrag.config import QRAGConfig, resolve_path
from qrag.embeddings.cache import EmbeddingDiskCache
from qrag.embeddings.hf_embedder import HuggingFaceEmbedder
from qrag.index.faiss_index import FAISSIndex
from qrag.models.classical_projection import ProjectionReranker, load_projection_head_from_checkpoint
from qrag.models.diversity_selector import DiversitySelectorConfig
from qrag.models.dense_retriever import DenseRetriever
from qrag.models.lexical_reranker import BM25CandidateReranker
from qrag.models.pipeline import DenseRerankPipeline
from qrag.models.quantum_rag import build_quantum_reranker_from_config


def load_retrieval_artifacts(
    cfg: QRAGConfig,
    root: Path,
) -> tuple[
    list[str],
    np.ndarray,
    HuggingFaceEmbedder,
    DenseRetriever,
    dict[str, int],
]:
    """Load chunk ids, vectors, embedder, dense retriever, id→row map."""

    corpus_dir = root / cfg.paths.artifacts_dir / "corpus"
    index_dir = root / cfg.paths.artifacts_dir / "faiss_index"
    emb_dir = root / cfg.paths.artifacts_dir / "embeddings"

    meta_path = index_dir / "index_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunk_ids = list(meta["chunk_ids"])

    cache = EmbeddingDiskCache(emb_dir)
    vectors = cache.load_if_valid(chunk_ids, cfg.embedding.model_name)
    if vectors is None:
        raise RuntimeError("Embeddings missing or not aligned with the FAISS index.")

    index = FAISSIndex()
    index.load_index(index_dir)
    embedder = HuggingFaceEmbedder(
        cfg.embedding.model_name,
        batch_size=cfg.embedding.batch_size,
        show_progress=False,
        max_seq_length=cfg.embedding.max_seq_length,
    )
    retriever = DenseRetriever(index, embedder, chunk_ids)
    id_to_row = {cid: i for i, cid in enumerate(chunk_ids)}
    return chunk_ids, vectors, embedder, retriever, id_to_row


def build_dense_rerank_pipeline(
    cfg: QRAGConfig,
    root: Path,
    vectors: np.ndarray,
    retriever: DenseRetriever,
    chunk_ids: list[str],
    id_to_row: dict[str, int],
    chunk_text_by_id: dict[str, str] | None = None,
    chunk_doc_by_id: dict[str, str] | None = None,
) -> tuple[DenseRerankPipeline, dict[str, Any]]:
    """Second-stage reranker (quantum, classical projection, or none) + candidate pool."""

    k = int(cfg.retrieval.top_k)
    second = None
    pool = max(k, int(cfg.retrieval.candidate_pool))
    rerank_pool = max(k, int(cfg.retrieval.rerank_pool))
    mode_report: dict[str, Any] = {"second_stage": "dense_only"}
    chunk_to_doc_id = chunk_doc_by_id or {}

    mode = str(cfg.retrieval.mode).lower().strip()
    if mode in {"bm25", "hybrid"}:
        alpha = None if mode == "bm25" else float(cfg.retrieval.hybrid_alpha)
        second = BM25CandidateReranker(hybrid_alpha=alpha)
        rp = cfg.quantum.rerank_pool if cfg.quantum.rerank_pool is not None else cfg.projection.inference.rerank_pool
        rerank_pool = max(k, int(rp))
        mode_report = {"second_stage": "bm25_hybrid" if mode == "hybrid" else "bm25"}
    elif cfg.quantum.enabled:
        if cfg.projection.inference.enabled:
            warnings.warn(
                "Both quantum.enabled and projection.inference.enabled; using quantum reranker.",
                stacklevel=2,
            )
        qc = cfg.quantum
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path: Path | None = None
        if qc.checkpoint_path:
            ckpt_path = resolve_path(root, qc.checkpoint_path)
        elif qc.use_projection:
            ckpt_path = resolve_path(root, cfg.projection.inference.checkpoint_path)
        if ckpt_path is not None and not ckpt_path.is_file():
            ckpt_path = None

        # Quantum interference diversity is handled inside the reranker (needs ψ vectors);
        # classical MMR diversity is handled externally in the pipeline.
        _use_q_div = bool(
            qc.diversity.enabled and qc.diversity.method == "quantum"
        )
        second = build_quantum_reranker_from_config(
            input_dim=int(vectors.shape[1]),
            use_projection=qc.use_projection,
            similarity=qc.similarity,
            epsilon=float(qc.epsilon),
            hidden_dim=int(qc.hidden_dim),
            output_dim=qc.output_dim,
            dropout=float(qc.dropout),
            checkpoint_path=ckpt_path,
            seed=cfg.seed,
            fusion_enabled=bool(qc.fusion.enabled),
            fusion_normalization=str(qc.fusion.normalization),
            dense_weight=float(qc.fusion.dense_weight),
            classical_weight=float(qc.fusion.classical_weight),
            quantum_weight=float(qc.fusion.quantum_weight),
            score_variant=str(qc.score_variant),
            overlap_blend_alpha=float(qc.overlap_blend_alpha),
            num_query_samples=int(qc.num_query_samples),
            use_entangled_bridge=bool(qc.use_entangled_bridge),
            entangle_alpha=float(qc.entangle_alpha),
            entangle_blend=float(qc.entangle_blend),
            num_bridge_docs=int(qc.num_bridge_docs),
            use_quantum_diversity=_use_q_div,
            quantum_diversity_lambda=float(qc.diversity.lambda_penalty),
            quantum_diversity_max_per_doc=int(qc.diversity.max_per_document),
            device=dev,
        )
        rp = qc.rerank_pool
        if rp is None:
            rp = cfg.retrieval.rerank_pool
        rerank_pool = max(k, int(rp))
        pool = max(pool, rerank_pool)
        mode_report = {
            "second_stage": "quantum_dm_rag",
            "quantum_use_projection": qc.use_projection,
            "quantum_similarity": qc.similarity,
            "quantum_score_variant": qc.score_variant,
            "num_query_samples": qc.num_query_samples,
            "use_entangled_bridge": qc.use_entangled_bridge,
            "entangle_alpha": qc.entangle_alpha,
            "entangle_blend": qc.entangle_blend,
            "use_quantum_diversity": _use_q_div,
            "fusion_enabled": qc.fusion.enabled,
            "fusion_weights": {
                "dense": qc.fusion.dense_weight,
                "classical": qc.fusion.classical_weight,
                "quantum": qc.fusion.quantum_weight,
            },
            "fusion_normalization": qc.fusion.normalization,
        }
    elif cfg.projection.inference.enabled:
        ckpt = resolve_path(root, cfg.projection.inference.checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Projection checkpoint not found: {ckpt}")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        head, meta = load_projection_head_from_checkpoint(ckpt, device=dev)
        emb_ck = str(meta.get("embedding_model_name", ""))
        if emb_ck and emb_ck != cfg.embedding.model_name:
            warnings.warn(
                f"Checkpoint trained with embedding {emb_ck!r} but config has "
                f"{cfg.embedding.model_name!r}.",
                stacklevel=2,
            )
        dev = next(head.parameters()).device
        second = ProjectionReranker(head, device=dev)
        rerank_pool = max(k, int(cfg.projection.inference.rerank_pool))
        pool = max(pool, rerank_pool)
        mode_report = {"second_stage": "classical_projection"}

    pipe = DenseRerankPipeline(
        retriever,
        chunk_vectors=vectors,
        id_to_row=id_to_row,
        chunk_text_by_id=chunk_text_by_id,
        reranker=second,
        candidate_pool=pool,
        rerank_pool=rerank_pool,
        final_top_k=k,
        diversity=DiversitySelectorConfig(
            enabled=bool(cfg.quantum.diversity.enabled),
            method=str(cfg.quantum.diversity.method),
            lambda_penalty=float(cfg.quantum.diversity.lambda_penalty),
            max_per_document=int(cfg.quantum.diversity.max_per_document),
        ),
        chunk_to_doc_id=chunk_to_doc_id,
        stress_enabled=bool(cfg.evaluation.stress_enabled),
        stress_noise_fraction=float(cfg.evaluation.stress_noise_fraction),
        stress_noise_candidates=int(cfg.evaluation.stress_noise_candidates),
        stress_seed=int(cfg.seed),
    )
    return pipe, mode_report

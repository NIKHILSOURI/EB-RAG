"""Run manifest JSON for reproducibility and fair comparison checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qrag.config import QRAGConfig, resolve_path


def build_run_manifest(
    cfg: QRAGConfig,
    root: Path,
    *,
    mode_report: dict[str, Any],
    experiment_output_subdir: str | None = None,
) -> dict[str, Any]:
    """Serializable config snapshot for a retrieval or RAG run."""

    pool = cfg.projection.inference.rerank_pool
    if cfg.quantum.enabled:
        pool = cfg.quantum.rerank_pool if cfg.quantum.rerank_pool is not None else pool

    gen_model = cfg.generation.hf_model
    if cfg.generation.backend.lower() == "ollama":
        gen_model = cfg.generation.ollama_model

    ckpt = resolve_path(root, cfg.projection.inference.checkpoint_path)
    q_ckpt = cfg.quantum.checkpoint_path
    if q_ckpt:
        q_ckpt = str(resolve_path(root, q_ckpt))

    out: dict[str, Any] = {
        "schema_version": 1,
        "dataset_name": cfg.dataset.name,
        "dataset_source_path": cfg.dataset.source_path,
        "embedding_model": cfg.embedding.model_name,
        "embedding_max_seq_length": cfg.embedding.max_seq_length,
        "chunking": {
            "chunk_size": cfg.chunking.chunk_size,
            "overlap": cfg.chunking.overlap,
            "tokenizer_model_name": cfg.chunking.tokenizer_model_name,
        },
        "retrieval_top_k": cfg.retrieval.top_k,
        "retrieval_mode": cfg.retrieval.mode,
        "retrieval_hybrid_alpha": cfg.retrieval.hybrid_alpha,
        "candidate_pool": int(pool),
        "generation": {
            "backend": cfg.generation.backend,
            "model": gen_model,
            "max_new_tokens": cfg.generation.max_new_tokens,
        },
        "rerank": {
            "second_stage": mode_report.get("second_stage", "unknown"),
            "projection_inference_enabled": cfg.projection.inference.enabled,
            "projection_checkpoint": str(ckpt) if ckpt.is_file() else str(ckpt),
            "quantum_enabled": cfg.quantum.enabled,
            "quantum_similarity": cfg.quantum.similarity,
            "quantum_checkpoint": q_ckpt,
        },
        "artifacts_dir": cfg.paths.artifacts_dir,
        "seed": cfg.seed,
        "reporting": {
            "run_name": cfg.reporting.run_name,
        },
    }
    if experiment_output_subdir:
        out["experiment_output_subdir"] = experiment_output_subdir
    return out


def manifest_compatible_for_comparison(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (ok, warnings) comparing two manifests for table merges."""

    warnings: list[str] = []
    keys = [
        ("embedding_model", "Embedding model"),
        ("dataset_name", "Dataset name"),
        ("retrieval_top_k", "retrieval_top_k"),
        ("candidate_pool", "candidate_pool"),
    ]
    for k, label in keys:
        if a.get(k) != b.get(k):
            warnings.append(f"{label} differs: {a.get(k)!r} vs {b.get(k)!r}")
    ga = (a.get("generation") or {}) if isinstance(a.get("generation"), dict) else {}
    gb = (b.get("generation") or {}) if isinstance(b.get("generation"), dict) else {}
    if ga.get("model") != gb.get("model") or ga.get("backend") != gb.get("backend"):
        warnings.append(
            f"Generator differs: {ga.get('backend')}/{ga.get('model')} vs "
            f"{gb.get('backend')}/{gb.get('model')}"
        )
    return (len(warnings) == 0, warnings)

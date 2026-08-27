"""CLI for corpus, embeddings, FAISS, retrieval, training, and full RAG experiments."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from qrag.config import find_project_root, load_config, resolve_path
from qrag.data.chunking import chunk_documents
from qrag.data.loaders import assign_gold_chunks, load_dataset_bundle
from qrag.embeddings.cache import EmbeddingDiskCache
from qrag.embeddings.hf_embedder import HuggingFaceEmbedder
from qrag.evaluation.retrieval_metrics import aggregate_retrieval_metrics
from qrag.evaluation.run_manifest import build_run_manifest
from qrag.experiment.retrieval_setup import build_dense_rerank_pipeline, load_retrieval_artifacts
from qrag.experiment.runner import run_experiment
from qrag.index.faiss_index import FAISSIndex
from qrag.models.projection_heads import build_projection_head
from qrag.persistence import load_chunks_jsonl, load_queries_jsonl, save_chunks_jsonl, save_queries_jsonl
from qrag.training.dataset import build_projection_training_dataset
from qrag.training.hard_negative_mining import mine_hard_negatives, save_mined_examples_jsonl
from qrag.training.trainer import ProjectionTrainer
from qrag.utils.repro import set_seed
from qrag.utils.third_party_logging import configure_third_party_loggers


def _project_root(config_path: Path) -> Path:
    """Repo root for paths in YAML (works for nested configs under ``configs/``)."""

    return find_project_root(config_path)


def cmd_build_corpus(config_path: Path) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    root = _project_root(config_path)
    artifacts = root / cfg.paths.artifacts_dir
    corpus_dir = artifacts / "corpus"
    data_src = resolve_path(root, cfg.dataset.source_path)

    documents, queries = load_dataset_bundle(
        cfg.dataset.name,
        str(data_src),
        max_samples=cfg.dataset.max_samples,
    )
    chunks = chunk_documents(
        documents,
        tokenizer_model_name=cfg.chunking.tokenizer_model_name,
        chunk_size=cfg.chunking.chunk_size,
        overlap=cfg.chunking.overlap,
    )
    queries = assign_gold_chunks(queries, chunks)

    save_chunks_jsonl(chunks, corpus_dir / "chunks.jsonl")
    save_queries_jsonl(queries, corpus_dir / "queries.jsonl")
    print(f"Wrote {len(chunks)} chunks and {len(queries)} queries to {corpus_dir}")


def cmd_build_embeddings(config_path: Path) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    root = _project_root(config_path)
    corpus_dir = root / cfg.paths.artifacts_dir / "corpus"
    emb_dir = root / cfg.paths.artifacts_dir / "embeddings"

    chunks = load_chunks_jsonl(corpus_dir / "chunks.jsonl")
    texts = [c.text for c in chunks]
    chunk_ids = [c.id for c in chunks]

    cache = EmbeddingDiskCache(emb_dir)
    cached = cache.load_if_valid(chunk_ids, cfg.embedding.model_name)
    if cached is not None:
        print(f"Loaded cached embeddings from {emb_dir} shape={cached.shape}")
        return

    embedder = HuggingFaceEmbedder(
        cfg.embedding.model_name,
        batch_size=cfg.embedding.batch_size,
        show_progress=True,
        max_seq_length=cfg.embedding.max_seq_length,
    )
    vectors = embedder.embed_documents(texts)
    cache.save(chunk_ids, cfg.embedding.model_name, vectors)
    print(f"Saved embeddings to {emb_dir} shape={vectors.shape}")


def cmd_build_index(config_path: Path) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    root = _project_root(config_path)
    emb_dir = root / cfg.paths.artifacts_dir / "embeddings"
    index_dir = root / cfg.paths.artifacts_dir / "faiss_index"

    cache = EmbeddingDiskCache(emb_dir)
    corpus_dir = root / cfg.paths.artifacts_dir / "corpus"
    chunk_ids = [c.id for c in load_chunks_jsonl(corpus_dir / "chunks.jsonl")]
    vectors = cache.load_if_valid(chunk_ids, cfg.embedding.model_name)
    if vectors is None:
        raise RuntimeError(
            "Embeddings missing or stale; run `build-embeddings` after `build-corpus`."
        )

    index = FAISSIndex()
    index.build_index(vectors)
    index.save_index(
        index_dir,
        extra={
            "chunk_ids": chunk_ids,
            "embedding_model": cfg.embedding.model_name,
        },
    )
    print(f"Saved FAISS index to {index_dir} ({len(chunk_ids)} vectors)")


def _load_retrieval_stack(
    config_path: Path,
):
    """Return (cfg, root, queries, chunk_ids, vectors, embedder, retriever, id_to_row)."""

    cfg = load_config(config_path)
    set_seed(cfg.seed)
    root = _project_root(config_path)
    corpus_dir = root / cfg.paths.artifacts_dir / "corpus"

    queries = load_queries_jsonl(corpus_dir / "queries.jsonl")
    max_q = cfg.evaluation.max_queries
    if max_q is not None:
        queries = queries[: int(max_q)]

    chunk_ids, vectors, embedder, retriever, id_to_row = load_retrieval_artifacts(cfg, root)
    return cfg, root, queries, chunk_ids, vectors, embedder, retriever, id_to_row


def _retrieval_ks(cfg) -> list[int]:
    if cfg.evaluation.ks:
        return sorted(set(int(x) for x in cfg.evaluation.ks))
    return [int(cfg.retrieval.top_k)]


def _candidate_pool_size(cfg) -> int:
    k = int(cfg.retrieval.top_k)
    if cfg.quantum.enabled:
        rp = cfg.quantum.rerank_pool
        return max(k, int(rp if rp is not None else cfg.projection.inference.rerank_pool))
    if cfg.projection.inference.enabled:
        return max(k, int(cfg.projection.inference.rerank_pool))
    return k


def cmd_evaluate_retrieval(config_path: Path) -> None:
    cfg, root, queries, chunk_ids, vectors, embedder, retriever, id_to_row = _load_retrieval_stack(
        config_path
    )
    chunks = load_chunks_jsonl(root / cfg.paths.artifacts_dir / "corpus" / "chunks.jsonl")
    chunk_text_by_id = {c.id: c.text for c in chunks}
    chunk_doc_by_id = {c.id: c.document_id for c in chunks}

    ks = _retrieval_ks(cfg)
    rankings: list[list[str]] = []
    gold_sets: list[frozenset[str]] = []
    skipped = 0

    pipeline, mode_report = build_dense_rerank_pipeline(
        cfg,
        root,
        vectors,
        retriever,
        chunk_ids,
        id_to_row,
        chunk_text_by_id=chunk_text_by_id,
        chunk_doc_by_id=chunk_doc_by_id,
    )

    for q in queries:
        if not q.gold_chunk_ids:
            skipped += 1
            continue
        qe = embedder.embed_queries([q.query])[0]
        hits, _ = pipeline.retrieve_from_query_embedding_profiled(qe, query_text=q.query)
        rankings.append([h.chunk_id for h in hits])
        gold_sets.append(q.gold_chunk_ids)

    agg = aggregate_retrieval_metrics(rankings, gold_sets, ks) if rankings else {}
    k0 = int(cfg.retrieval.top_k)
    recall_k0 = agg.get("recall_at_k", {}).get(k0, 0.0) if agg else 0.0
    report = {
        "num_queries": len(queries),
        "evaluated": len(rankings),
        "skipped_no_gold_chunks": skipped,
        "retrieval_top_k": k0,
        "candidate_pool": _candidate_pool_size(cfg),
        "ks_evaluated": ks,
        "projection_rerank": cfg.projection.inference.enabled,
        "quantum_rerank": cfg.quantum.enabled,
        **mode_report,
        "metrics_at_k": agg,
        "recall_at_k": recall_k0,
        "mrr_at_k": agg.get("mrr_at_k", {}).get(k0, 0.0) if agg else 0.0,
        "ndcg_at_k": agg.get("ndcg_at_k", {}).get(k0, 0.0) if agg else 0.0,
        "precision_at_k": agg.get("precision_at_k", {}).get(k0, 0.0) if agg else 0.0,
        "hit_rate_at_k": agg.get("hit_rate_at_k", {}).get(k0, 0.0) if agg else 0.0,
        "context_precision_at_k": agg.get("precision_at_k", {}).get(k0, 0.0) if agg else 0.0,
        "context_recall_at_k": recall_k0,
    }
    print(json.dumps(report, indent=2))

    eval_dir = root / cfg.paths.artifacts_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "retrieval_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    man = build_run_manifest(cfg, root, mode_report=mode_report)
    man["retrieval_metrics_path"] = str((eval_dir / "retrieval_metrics.json").resolve())
    (eval_dir / "run_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"Wrote {eval_dir / 'retrieval_metrics.json'}")


def cmd_train_projection(config_path: Path) -> None:
    cfg, root, queries, chunk_ids, vectors, embedder, retriever, _id_to_row = _load_retrieval_stack(
        config_path
    )

    queries_train = [q for q in queries if q.gold_chunk_ids]
    if not queries_train:
        raise RuntimeError("No queries with gold_chunk_ids; cannot train projection.")

    texts = [q.query for q in queries_train]
    q_mat = embedder.embed_documents(texts)

    pt = cfg.projection.train
    chunks = load_chunks_jsonl(root / cfg.paths.artifacts_dir / "corpus" / "chunks.jsonl")
    chunks_by_id = {c.id: c for c in chunks}
    mined = mine_hard_negatives(
        queries_train,
        q_mat,
        chunk_ids,
        chunks_by_id,
        retriever,
        candidate_pool=int(pt.candidate_pool),
        hard_negatives_per_query=int(pt.hard_negatives),
        random_negatives_per_query=int(pt.random_negatives),
        answer_aware=bool(pt.answer_aware_positives),
        rng=np.random.default_rng(cfg.seed),
    )
    if pt.save_mined_examples:
        mined_path = root / cfg.paths.artifacts_dir / "projection" / "mined_negatives.jsonl"
        save_mined_examples_jsonl(mined_path, mined)
        print(f"Mined negatives written to {mined_path}")
    rows = build_projection_training_dataset(
        queries_train,
        q_mat,
        vectors,
        chunk_ids,
        retriever,
        candidate_pool=int(pt.candidate_pool),
        num_negatives=int(pt.num_negatives),
        rng=np.random.default_rng(cfg.seed),
        mined_examples=mined,
    )
    if not rows:
        raise RuntimeError(
            "Training set empty after hard-negative mining; lower num_negatives or "
            "increase candidate_pool / corpus size."
        )

    input_dim = int(vectors.shape[1])
    out_dim = cfg.projection.output_dim
    if out_dim is None:
        out_dim = input_dim

    head = build_projection_head(
        str(cfg.projection.head_type),
        input_dim,
        hidden_dim=int(cfg.projection.hidden_dim),
        output_dim=int(out_dim),
        dropout=float(cfg.projection.dropout),
    )

    loss_k = str(pt.loss).lower().strip()
    if loss_k not in ("triplet", "infonce", "born_rule"):
        raise ValueError("projection.train.loss must be 'triplet', 'infonce', or 'born_rule'")

    trainer = ProjectionTrainer(
        head,
        lr=float(pt.lr),
        weight_decay=float(pt.weight_decay),
        loss=loss_k,  # type: ignore[arg-type]
        margin=float(pt.margin),
        temperature=float(pt.temperature),
        embedding_model_name=cfg.embedding.model_name,
        head_type=str(cfg.projection.head_type),
        head_meta={
            "input_dim": input_dim,
            "hidden_dim": int(cfg.projection.hidden_dim),
            "output_dim": int(out_dim),
            "dropout": float(cfg.projection.dropout),
        },
    )

    ckpt_dir = root / cfg.paths.artifacts_dir / pt.checkpoint_subdir
    trainer.fit(
        rows,
        batch_size=int(pt.batch_size),
        epochs=int(pt.epochs),
        checkpoint_dir=ckpt_dir,
        seed=cfg.seed,
        validation_split=float(pt.validation_split),
        early_stopping_patience=int(pt.early_stopping_patience),
        show_progress=True,
        on_epoch_end=lambda ep, loss: print(f"epoch {ep} loss={loss:.6f}"),
    )
    print(f"Checkpoints written under {ckpt_dir}")


def cmd_run_experiment(config_path: Path) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    root = _project_root(config_path)
    summary = run_experiment(cfg, root)
    print(json.dumps(summary, indent=2))


def _dataset_report_subdir(cfg) -> str:
    n = str(cfg.dataset.name).lower().strip()
    if "hotpot" in n:
        return "hotpotqa"
    return "natural_questions"


def cmd_compare_runs(
    run_dirs: list[Path],
    out_dir: Path | None,
    config_path: Path | None,
    *,
    k: int | None,
    save_latex: bool,
    qualitative_results: Path | None,
    qualitative_baseline: Path | None,
    num_qualitative: int,
) -> None:
    from qrag.evaluation.reports import export_report_bundle, write_qualitative_bundle

    root = _project_root(config_path) if config_path else Path.cwd()
    if out_dir is None:
        if config_path is None:
            raise SystemExit("Provide --out or --config for default report_dir")
        cfg = load_config(config_path)
        out_dir = root / cfg.reporting.report_dir / _dataset_report_subdir(cfg)
    cfg_flags = load_config(config_path) if config_path else None
    save_csv = getattr(cfg_flags.evaluation, "save_csv", True) if cfg_flags else True
    save_json = getattr(cfg_flags.evaluation, "save_json", True) if cfg_flags else True
    save_md = getattr(cfg_flags.evaluation, "save_markdown", True) if cfg_flags else True
    rep = export_report_bundle(
        run_dirs,
        out_dir,
        k=k,
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_md,
        save_latex=save_latex,
    )
    print(json.dumps(rep, indent=2))
    if qualitative_results and qualitative_results.is_file():
        nq = cfg_flags.reporting.num_qualitative_examples if cfg_flags is not None else num_qualitative
        write_qualitative_bundle(
            qualitative_results,
            out_dir,
            baseline_results_jsonl=qualitative_baseline,
            n=nq,
        )
        print(f"Wrote qualitative examples under {out_dir}")


def cmd_build_report_tables(config_path: Path, run_dirs: list[Path], out_dir: Path | None, k: int | None) -> None:
    cmd_compare_runs(
        run_dirs,
        out_dir,
        config_path,
        k=k,
        save_latex=False,
        qualitative_results=None,
        qualitative_baseline=None,
        num_qualitative=20,
    )


def cmd_export_latex_tables(csv_path: Path, tex_path: Path) -> None:
    from qrag.evaluation.latex_export import csv_to_latex_file

    csv_to_latex_file(csv_path, tex_path)
    print(f"Wrote {tex_path}")


def _config_default() -> Path:
    return Path("configs/default.yaml")


def main() -> None:
    configure_third_party_loggers()
    parser = argparse.ArgumentParser(prog="qrag")
    sub = parser.add_subparsers(dest="command", required=True)

    cfg_help = "Path to YAML config (default: configs/default.yaml)"

    p_corpus = sub.add_parser("build-corpus", help="Load raw data, chunk, write corpus JSONL")
    p_corpus.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_emb = sub.add_parser("build-embeddings", help="Encode chunks (with disk cache)")
    p_emb.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_idx = sub.add_parser("build-index", help="Build and save FAISS IndexFlatIP")
    p_idx.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_ev = sub.add_parser("evaluate-retrieval", help="Dense retrieval metrics on saved corpus")
    p_ev.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_tr = sub.add_parser(
        "train-projection",
        help="Train projection head on hard negatives from dense retrieval",
    )
    p_tr.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_exp = sub.add_parser(
        "run-experiment",
        help="End-to-end RAG: retrieve, rerank, prompt, generate; save results and metrics",
    )
    p_exp.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)

    p_cmp = sub.add_parser(
        "compare-runs",
        help="Merge experiment directories into CSV/JSON/Markdown comparison tables",
    )
    p_cmp.add_argument("--runs", type=Path, nargs="+", required=True, help="Experiment dirs (each with summary.json or retrieval_metrics.json)")
    p_cmp.add_argument("--out", type=Path, default=None, help="Output directory for tables")
    p_cmp.add_argument("--config", type=Path, default=None, help="YAML for default --out and export flags")
    p_cmp.add_argument("--k", type=int, default=None, help="Metric cutoff k (default: from first run)")
    p_cmp.add_argument("--latex", action="store_true", help="Also write .tex tabular files")
    p_cmp.add_argument("--qualitative-results", type=Path, default=None, help="results.jsonl for qualitative export")
    p_cmp.add_argument("--qualitative-baseline", type=Path, default=None, help="Baseline results.jsonl for deltas")
    p_cmp.add_argument("--num-qualitative", type=int, default=20)

    p_br = sub.add_parser(
        "build-report-tables",
        help="Same as compare-runs (paper tables); prefers --config for output path",
    )
    p_br.add_argument("--config", type=Path, default=_config_default(), help=cfg_help)
    p_br.add_argument("--runs", type=Path, nargs="+", required=True)
    p_br.add_argument("--out", type=Path, default=None)
    p_br.add_argument("--k", type=int, default=None)

    p_tex = sub.add_parser("export-latex-tables", help="Convert a CSV table to a minimal .tex tabular")
    p_tex.add_argument("--csv", type=Path, required=True)
    p_tex.add_argument("--tex", type=Path, required=True)

    args = parser.parse_args()
    config_path: Path = args.config
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path.resolve()}")

    if args.command == "build-corpus":
        cmd_build_corpus(config_path)
    elif args.command == "build-embeddings":
        cmd_build_embeddings(config_path)
    elif args.command == "build-index":
        cmd_build_index(config_path)
    elif args.command == "evaluate-retrieval":
        cmd_evaluate_retrieval(config_path)
    elif args.command == "train-projection":
        cmd_train_projection(config_path)
    elif args.command == "run-experiment":
        cmd_run_experiment(config_path)
    elif args.command == "compare-runs":
        cmd_compare_runs(
            list(args.runs),
            args.out,
            args.config,
            k=args.k,
            save_latex=args.latex,
            qualitative_results=args.qualitative_results,
            qualitative_baseline=args.qualitative_baseline,
            num_qualitative=args.num_qualitative,
        )
    elif args.command == "build-report-tables":
        cmd_build_report_tables(args.config, list(args.runs), args.out, args.k)
    elif args.command == "export-latex-tables":
        cmd_export_latex_tables(args.csv, args.tex)
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

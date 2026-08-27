"""Run full RAG experiment and save results, metrics, and run manifest."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from qrag.config import QRAGConfig
from qrag.data.schemas import QueryExample
from qrag.data.gold_utils import reference_answers_from_query
from qrag.evaluation.context_metrics import context_precision_at_k, context_recall_at_k
from qrag.evaluation.faithfulness import compute_faithfulness
from qrag.evaluation.generation_metrics import best_em_f1_over_references
from qrag.evaluation.hotpot_support_metrics import supporting_facts_prf
from qrag.evaluation.retrieval_metrics import aggregate_retrieval_metrics
from qrag.evaluation.run_manifest import build_run_manifest
from qrag.evaluation.runtime_metrics import summarize_timings
from qrag.evaluation.stress_tests import write_stress_report
from qrag.experiment.generator_factory import build_generator, build_prompt_builder
from qrag.experiment.retrieval_setup import build_dense_rerank_pipeline, load_retrieval_artifacts
from qrag.persistence import load_chunks_jsonl, load_queries_jsonl
from qrag.rag_pipeline import RagPipeline
from qrag.utils.repro import set_seed


def _dataset_slug(cfg: QRAGConfig) -> str:
    n = cfg.dataset.name.strip().lower().replace(" ", "_")
    if n in {"natural_questions", "nq"}:
        return "natural_questions"
    if n in {"hotpotqa", "hotpot"}:
        return "hotpotqa"
    return n


def _ks_list(cfg: QRAGConfig) -> list[int]:
    if cfg.evaluation.ks:
        return sorted(set(int(x) for x in cfg.evaluation.ks))
    return [int(cfg.retrieval.top_k)]


def run_experiment(
    cfg: QRAGConfig,
    root: Path,
    *,
    queries_path: Path | None = None,
) -> dict[str, Any]:
    """Execute RAG on queries; write ``results.jsonl``, ``summary.json``, ``run_manifest.json``."""

    set_seed(cfg.seed)
    corpus_dir = root / cfg.paths.artifacts_dir / "corpus"
    qp = queries_path or (corpus_dir / "queries.jsonl")
    queries = load_queries_jsonl(qp)
    if cfg.evaluation.max_queries is not None:
        queries = queries[: int(cfg.evaluation.max_queries)]
    if cfg.experiment.max_queries is not None:
        queries = queries[: int(cfg.experiment.max_queries)]

    chunk_ids, vectors, embedder, retriever, id_to_row = load_retrieval_artifacts(cfg, root)
    chunks = load_chunks_jsonl(corpus_dir / "chunks.jsonl")
    chunks_by_id = {c.id: c for c in chunks}

    pipe, mode_report = build_dense_rerank_pipeline(
        cfg,
        root,
        vectors,
        retriever,
        chunk_ids,
        id_to_row,
        chunk_text_by_id={c.id: c.text for c in chunks},
        chunk_doc_by_id={c.id: c.document_id for c in chunks},
    )

    gen_cfg = cfg.generation
    pb = build_prompt_builder(gen_cfg)
    generator = build_generator(gen_cfg, pb)
    workers = int(cfg.experiment.parallel_workers)
    retrieval_lock = threading.Lock() if workers > 1 else None
    rag = RagPipeline(
        embedder=embedder,
        dense_rerank=pipe,
        chunks_by_id=chunks_by_id,
        prompt_builder=pb,
        generator=generator,
        retrieval_lock=retrieval_lock,
    )

    out_dir = root / cfg.paths.artifacts_dir / cfg.experiment.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    ks = _ks_list(cfg)
    k_primary = int(cfg.retrieval.top_k)
    faith_mode = cfg.evaluation.faithfulness_mode
    do_faith = cfg.evaluation.compute_faithfulness
    hotpot_support = cfg.evaluation.compute_hotpot_support and _dataset_slug(cfg) == "hotpotqa"

    def process_query(q: QueryExample) -> dict[str, Any]:
        refs = reference_answers_from_query(q)
        res, timing = rag.answer_query_profiled(
            q.query_id, q.query, extra_meta={"gold_references": refs}
        )
        em, f1 = (False, 0.0)
        if refs:
            em, f1 = best_em_f1_over_references(res.answer, refs)

        if do_faith:
            fscore, fmethod = compute_faithfulness(
                res.answer, res.retrieved_texts, mode=faith_mode
            )
            faith = float(fscore) if fscore is not None else 0.0
        else:
            faith, fmethod = 0.0, "disabled"

        gold = q.gold_chunk_ids
        rids = res.retrieved_chunk_ids
        doc_ids = []
        for cid in rids:
            ch = chunks_by_id.get(cid)
            if ch is not None:
                doc_ids.append(ch.document_id)

        sp_meta: dict[str, Any] | None = None
        if hotpot_support:
            st = q.metadata.get("supporting_fact_titles")
            sp = supporting_facts_prf(rids, chunks_by_id, st) if st else None
            if sp is not None:
                sp_meta = {
                    "support_precision": sp.precision,
                    "support_recall": sp.recall,
                    "support_f1": sp.f1,
                    "support_approximation": sp.approximation,
                    "all_supporting_docs_covered_top_k": bool(sp.recall >= 0.999999),
                }

        retrieved_scores = [float(h.score) for h in res.hits]
        dense_scores = [
            float((h.score_breakdown or {}).get("dense_score", h.score)) for h in res.hits
        ]
        classical_scores = [
            float((h.score_breakdown or {}).get("classical_score", 0.0)) for h in res.hits
        ]
        quantum_scores = [
            float((h.score_breakdown or {}).get("quantum_score", 0.0)) for h in res.hits
        ]
        unique_docs = len(set(doc_ids))

        rec: dict[str, Any] = {
            "query_id": res.query_id,
            "dataset": _dataset_slug(cfg),
            "retrieval_mode": mode_report.get("second_stage", "unknown"),
            "question": res.query,
            "retrieved_chunk_ids": rids,
            "retrieved_document_ids": doc_ids,
            "retrieved_texts": res.retrieved_texts,
            "retrieved_scores": retrieved_scores,
            "dense_scores": dense_scores,
            "classical_scores": classical_scores,
            "quantum_scores": quantum_scores,
            "unique_source_docs_in_top_k": unique_docs,
            "prompt": res.prompt,
            "gold_answer_references": refs,
            "generated_answer": res.answer,
            "exact_match": em,
            "f1": f1,
            "faithfulness": faith if do_faith else None,
            "faithfulness_method": fmethod,
            "retrieval_time_ms": timing["dense_retrieval_ms"] + timing["rerank_ms"],
            "rerank_ms": timing["rerank_ms"],
            "rerank_time_ms": timing["rerank_ms"],
            "generation_ms": timing["generation_ms"],
            "generation_time_ms": timing["generation_ms"],
            "query_embed_ms": timing["query_embed_ms"],
            "dense_retrieval_ms": timing["dense_retrieval_ms"],
            "total_query_ms": timing["total_query_ms"],
        }
        for kk in ks:
            rec[f"context_precision_at_{kk}"] = (
                context_precision_at_k(rids, gold, kk) if gold else None
            )
            rec[f"context_recall_at_{kk}"] = (
                context_recall_at_k(rids, gold, kk) if gold else None
            )
        if sp_meta:
            rec.update(sp_meta)
        else:
            rec["support_precision"] = None
            rec["support_recall"] = None
            rec["support_f1"] = None
            rec["support_approximation"] = None
            rec["all_supporting_docs_covered_top_k"] = None

        return rec

    if workers <= 1:
        per_query_rows = []
        query_iter = tqdm(queries, desc="run-experiment", unit="query", leave=False)
        for q in query_iter:
            per_query_rows.append(process_query(q))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            per_query_rows = list(
                tqdm(
                    ex.map(process_query, queries),
                    total=len(queries),
                    desc="run-experiment",
                    unit="query",
                    leave=False,
                )
            )

    scored = 0
    no_ref = 0
    for q in queries:
        refs = reference_answers_from_query(q)
        if not refs:
            no_ref += 1
        else:
            scored += 1

    ems: list[float] = []
    f1s: list[float] = []
    for q, rec in zip(queries, per_query_rows, strict=True):
        refs = reference_answers_from_query(q)
        if refs:
            ems.append(1.0 if rec["exact_match"] else 0.0)
            f1s.append(float(rec["f1"]))

    faiths: list[float] = []
    if do_faith:
        faiths = [float(rec["faithfulness"]) for rec in per_query_rows]

    ctx_prec: dict[int, list[float]] = {k: [] for k in ks}
    ctx_rec: dict[int, list[float]] = {k: [] for k in ks}
    for q, rec in zip(queries, per_query_rows, strict=True):
        gold = q.gold_chunk_ids
        if gold and cfg.evaluation.compute_context_metrics:
            for kk in ks:
                ctx_prec[kk].append(float(rec[f"context_precision_at_{kk}"]))
                ctx_rec[kk].append(float(rec[f"context_recall_at_{kk}"]))

    sup_prec: list[float] = []
    sup_rec: list[float] = []
    sup_f1: list[float] = []
    for q, rec in zip(queries, per_query_rows, strict=True):
        if hotpot_support and rec.get("support_precision") is not None:
            sup_prec.append(float(rec["support_precision"]))
            sup_rec.append(float(rec["support_recall"]))
            sup_f1.append(float(rec["support_f1"]))

    if cfg.evaluation.save_per_query:
        with results_path.open("w", encoding="utf-8") as f:
            for rec in per_query_rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_stress_report(out_dir / "stress_test_report.json", per_query_rows)

    valid_rankings = [
        per_query_rows[i]["retrieved_chunk_ids"]
        for i in range(len(queries))
        if queries[i].gold_chunk_ids
    ]
    valid_gold = [queries[i].gold_chunk_ids for i in range(len(queries)) if queries[i].gold_chunk_ids]
    retrieval_slice = (
        aggregate_retrieval_metrics(valid_rankings, valid_gold, ks)
        if valid_rankings
        else {}
    )

    mean_ctx_p = {
        kk: (sum(ctx_prec[kk]) / len(ctx_prec[kk]) if ctx_prec[kk] else None) for kk in ks
    }
    mean_ctx_r = {
        kk: (sum(ctx_rec[kk]) / len(ctx_rec[kk]) if ctx_rec[kk] else None) for kk in ks
    }

    timing_summary = summarize_timings(per_query_rows) if per_query_rows else None

    summary = {
        "num_queries": len(queries),
        "experiment_parallel_workers": workers,
        "queries_with_references": scored,
        "queries_without_references": no_ref,
        "k_primary": k_primary,
        "ks_evaluated": ks,
        "retrieval": mode_report,
        "retrieval_metrics_macro": retrieval_slice,
        "generation_backend": gen_cfg.backend,
        "mean_exact_match": sum(ems) / len(ems) if ems else None,
        "mean_f1": sum(f1s) / len(f1s) if f1s else None,
        "mean_faithfulness": sum(faiths) / len(faiths) if faiths else None,
        "mean_context_precision_at_k": mean_ctx_p,
        "mean_context_recall_at_k": mean_ctx_r,
        "mean_support_precision": sum(sup_prec) / len(sup_prec) if sup_prec else None,
        "mean_support_recall": sum(sup_rec) / len(sup_rec) if sup_rec else None,
        "mean_support_f1": sum(sup_f1) / len(sup_f1) if sup_f1 else None,
        "hotpot_all_supporting_docs_covered_rate": (
            sum(
                1
                for r in per_query_rows
                if r.get("all_supporting_docs_covered_top_k") is True
            )
            / max(
                1,
                sum(
                    1
                    for r in per_query_rows
                    if r.get("all_supporting_docs_covered_top_k") is not None
                ),
            )
            if hotpot_support
            else None
        ),
        "timing_summary": timing_summary.to_dict() if timing_summary else None,
        "run_name": cfg.reporting.run_name,
        "output_dir": str(out_dir.resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = build_run_manifest(
        cfg,
        root,
        mode_report=mode_report,
        experiment_output_subdir=cfg.experiment.output_subdir,
    )
    manifest["per_query_results"] = str(results_path.resolve()) if cfg.evaluation.save_per_query else None
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return summary

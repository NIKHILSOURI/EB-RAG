"""Build paper-style comparison tables from loaded runs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from qrag.evaluation.latex_export import rows_to_latex_tabular
from qrag.evaluation.loading import LoadedRun, dataset_label, load_run_directory, model_row_label
from qrag.evaluation.run_manifest import manifest_compatible_for_comparison
from qrag.evaluation.statistics import (
    aligned_values_from_rows,
    format_mean_std_ci,
    mean_std_ci,
    paired_permutation_pvalue,
)


def _k_from_run(manifest: dict[str, Any], summary: dict[str, Any] | None) -> int:
    if summary and summary.get("k_primary") is not None:
        return int(summary["k_primary"])
    return int(manifest.get("retrieval_top_k", 10))


def _metric_k(inner: dict[str, Any], k: int) -> float | None:
    if not inner:
        return None
    v = inner.get(k)
    if v is None:
        v = inner.get(str(k))
    return float(v) if v is not None else None


def _get_retrieval_at_k(
    run: LoadedRun,
    metric: str,
    k: int,
) -> float | None:
    if run.kind == "retrieval" and run.retrieval_metrics:
        m = run.retrieval_metrics.get("metrics_at_k") or {}
        return _metric_k(m.get(metric) or {}, k)
    if run.summary:
        m = run.summary.get("retrieval_metrics_macro") or {}
        return _metric_k(m.get(metric) or {}, k)
    return None


def _mean_faithfulness(summary: dict[str, Any] | None) -> float | None:
    if not summary:
        return None
    v = summary.get("mean_faithfulness")
    return float(v) if v is not None else None


def _ctx_at_k(summary: dict[str, Any] | None, k: int, key: str) -> float | None:
    if not summary:
        return None
    d = summary.get(key) or {}
    if isinstance(d, dict):
        v = d.get(k)
        if v is None:
            v = d.get(str(k))
        return float(v) if v is not None else None
    return None


def compare_runs_warn(runs: list[LoadedRun]) -> list[str]:
    """Cross-check manifests; return warning strings."""

    if len(runs) < 2:
        return []
    base = runs[0].manifest
    w: list[str] = []
    for r in runs[1:]:
        ok, msgs = manifest_compatible_for_comparison(base, r.manifest)
        if not ok:
            w.extend(msgs)
    return w


def build_retrieval_comparison_rows(runs: list[LoadedRun], k: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        manifest = run.manifest
        summary = run.summary
        kk = k if k is not None else _k_from_run(manifest, summary)
        rm = run.retrieval_metrics if run.kind == "retrieval" else None
        pool = (rm or {}).get("candidate_pool") or manifest.get("candidate_pool")
        rows.append(
            {
                "Model": model_row_label(manifest, rm),
                "Dataset": dataset_label(manifest),
                f"Recall@{kk}": _get_retrieval_at_k(run, "recall_at_k", kk),
                f"MRR@{kk}": _get_retrieval_at_k(run, "mrr_at_k", kk),
                f"nDCG@{kk}": _get_retrieval_at_k(run, "ndcg_at_k", kk),
                f"Precision@{kk}": _get_retrieval_at_k(run, "precision_at_k", kk),
                f"HitRate@{kk}": _get_retrieval_at_k(run, "hit_rate_at_k", kk),
                "CandidatePoolN": pool,
                "FinalTopK": manifest.get("retrieval_top_k") or kk,
            }
        )
    return rows


def build_generation_comparison_rows(runs: list[LoadedRun], k: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        if run.kind != "rag" or not run.summary:
            continue
        manifest = run.manifest
        summary = run.summary
        kk = k if k is not None else _k_from_run(manifest, summary)
        rows.append(
            {
                "Model": model_row_label(manifest, run.retrieval_metrics),
                "Dataset": dataset_label(manifest),
                "ExactMatch": summary.get("mean_exact_match"),
                "F1": summary.get("mean_f1"),
                "Faithfulness": summary.get("mean_faithfulness"),
                "ContextPrecision": _ctx_at_k(summary, kk, "mean_context_precision_at_k"),
                "ContextRecall": _ctx_at_k(summary, kk, "mean_context_recall_at_k"),
                "QueriesWithReferences": summary.get("queries_with_references"),
            }
        )
    return rows


def build_combined_summary_rows(runs: list[LoadedRun], k: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        if run.kind != "rag" or not run.summary:
            continue
        manifest = run.manifest
        summary = run.summary
        kk = k if k is not None else _k_from_run(manifest, summary)
        rows.append(
            {
                "Dataset": dataset_label(manifest),
                "Model": model_row_label(manifest, run.retrieval_metrics),
                f"Recall@{kk}": _get_retrieval_at_k(run, "recall_at_k", kk),
                f"MRR@{kk}": _get_retrieval_at_k(run, "mrr_at_k", kk),
                f"nDCG@{kk}": _get_retrieval_at_k(run, "ndcg_at_k", kk),
                "EM": summary.get("mean_exact_match"),
                "F1": summary.get("mean_f1"),
                "Faithfulness": summary.get("mean_faithfulness"),
            }
        )
    return rows


def _group_runs_by_model_dataset(runs: list[LoadedRun]) -> dict[tuple[str, str], list[LoadedRun]]:
    grouped: dict[tuple[str, str], list[LoadedRun]] = {}
    for run in runs:
        model = model_row_label(run.manifest, run.retrieval_metrics)
        ds = dataset_label(run.manifest)
        grouped.setdefault((ds, model), []).append(run)
    return grouped


def _run_metric_value(run: LoadedRun, key: str, k: int) -> float | None:
    if key in {"EM", "F1", "Faithfulness"}:
        if not run.summary:
            return None
        m = {
            "EM": run.summary.get("mean_exact_match"),
            "F1": run.summary.get("mean_f1"),
            "Faithfulness": run.summary.get("mean_faithfulness"),
        }[key]
        return float(m) if m is not None else None
    retrieval_map = {
        "Recall": "recall_at_k",
        "MRR": "mrr_at_k",
        "nDCG": "ndcg_at_k",
    }
    if key in retrieval_map:
        return _get_retrieval_at_k(run, retrieval_map[key], k)
    return None


def build_seed_summary_rows(runs: list[LoadedRun], k: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not runs:
        return rows
    kk = k if k is not None else _k_from_run(runs[0].manifest, runs[0].summary)
    grouped = _group_runs_by_model_dataset([r for r in runs if r.kind == "rag" and r.summary])
    for (ds, model), rr in sorted(grouped.items()):
        metrics: dict[str, list[float]] = {
            f"Recall@{kk}": [],
            f"MRR@{kk}": [],
            f"nDCG@{kk}": [],
            "EM": [],
            "F1": [],
            "Faithfulness": [],
        }
        for run in rr:
            for m_name, short in (
                (f"Recall@{kk}", "Recall"),
                (f"MRR@{kk}", "MRR"),
                (f"nDCG@{kk}", "nDCG"),
                ("EM", "EM"),
                ("F1", "F1"),
                ("Faithfulness", "Faithfulness"),
            ):
                v = _run_metric_value(run, short, kk)
                if v is not None:
                    metrics[m_name].append(v)
        row: dict[str, Any] = {"Dataset": ds, "Model": model, "Seeds": len(rr)}
        for mk, vals in metrics.items():
            row[f"{mk} Mean+-Std [95% CI]"] = format_mean_std_ci(vals, decimals=4)
        rows.append(row)
    return rows


def build_hotpot_support_rows(runs: list[LoadedRun]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        if run.kind != "rag" or not run.summary:
            continue
        if "hotpot" not in dataset_label(run.manifest).lower():
            continue
        s = run.summary
        rows.append(
            {
                "Model": model_row_label(run.manifest, run.retrieval_metrics),
                "SupportPrecision": s.get("mean_support_precision"),
                "SupportRecall": s.get("mean_support_recall"),
                "SupportF1": s.get("mean_support_f1"),
                "AnswerEM": s.get("mean_exact_match"),
                "AnswerF1": s.get("mean_f1"),
            }
        )
    return rows


def build_runtime_rows(runs: list[LoadedRun]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        if run.kind != "rag" or not run.summary:
            continue
        ts = (run.summary or {}).get("timing_summary") or {}
        gen = run.manifest.get("generation") or {}
        rows.append(
            {
                "Model": model_row_label(run.manifest, run.retrieval_metrics),
                "Dataset": dataset_label(run.manifest),
                "AvgRetrievalMs": ts.get("avg_dense_retrieval_ms", 0)
                + ts.get("avg_rerank_ms", 0)
                + ts.get("avg_query_embed_ms", 0),
                "AvgRerankMs": ts.get("avg_rerank_ms"),
                "AvgGenerationMs": ts.get("avg_generation_ms"),
                "TotalWallMs": ts.get("total_wall_ms"),
                "NumQueries": ts.get("num_queries"),
                "EmbeddingModel": run.manifest.get("embedding_model"),
                "GeneratorModel": gen.get("model"),
            }
        )
    return rows


def build_ablation_rows(
    runs: list[LoadedRun],
    *,
    ablation_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """One row per run with optional ablation label from ``reporting.run_name`` or path."""

    rows = []
    for i, run in enumerate(runs):
        if run.kind != "rag" or not run.summary:
            continue
        manifest = run.manifest
        summary = run.summary
        kk = _k_from_run(manifest, summary)
        label = None
        if ablation_names and i < len(ablation_names):
            label = ablation_names[i]
        else:
            label = run.summary.get("run_name") if run.summary else None
            if not label:
                label = (run.manifest.get("reporting") or {}).get("run_name")
            if not label:
                label = run.root.name or str(run.root)
        rows.append(
            {
                "Dataset": dataset_label(manifest),
                "AblationName": label,
                f"Recall@{kk}": _get_retrieval_at_k(run, "recall_at_k", kk),
                f"MRR@{kk}": _get_retrieval_at_k(run, "mrr_at_k", kk),
                f"nDCG@{kk}": _get_retrieval_at_k(run, "ndcg_at_k", kk),
                "EM": summary.get("mean_exact_match"),
                "F1": summary.get("mean_f1"),
                "Faithfulness": summary.get("mean_faithfulness"),
            }
        )
    return rows


def build_significance_rows(
    runs: list[LoadedRun],
    *,
    baseline_model: str = "Dense baseline",
) -> list[dict[str, Any]]:
    """Per-query paired permutation significance vs baseline within each dataset."""
    out: list[dict[str, Any]] = []
    grouped = _group_runs_by_model_dataset([r for r in runs if r.kind == "rag" and r.per_query_rows])
    datasets = sorted(set(ds for ds, _ in grouped.keys()))
    for ds in datasets:
        baseline_candidates = grouped.get((ds, baseline_model), [])
        if not baseline_candidates:
            continue
        base = baseline_candidates[0]
        for (dds, model), rr in sorted(grouped.items()):
            if dds != ds or model == baseline_model:
                continue
            cur = rr[0]
            rows_a = cur.per_query_rows or []
            rows_b = base.per_query_rows or []
            for metric_key, label in (("exact_match", "EM"), ("f1", "F1"), ("faithfulness", "Faithfulness")):
                aa, bb = aligned_values_from_rows(rows_a, rows_b, metric_key)
                if not aa or not bb:
                    continue
                sig = paired_permutation_pvalue(aa, bb)
                if sig is None:
                    continue
                out.append(
                    {
                        "Dataset": ds,
                        "Model": model,
                        "Baseline": baseline_model,
                        "Metric": label,
                        "DeltaMean": sig["delta_mean"],
                        "PValue": sig["p_value"],
                        "Significant@0.05": bool(sig["p_value"] < 0.05),
                        "NPairedQueries": int(sig["n"]),
                    }
                )
    return out


def build_latency_quality_rows(runs: list[LoadedRun], k: int | None = None) -> list[dict[str, Any]]:
    """Compact tradeoff table used in paper discussion."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        if run.kind != "rag" or not run.summary:
            continue
        ts = (run.summary or {}).get("timing_summary") or {}
        kk = k if k is not None else _k_from_run(run.manifest, run.summary)
        f1 = run.summary.get("mean_f1")
        em = run.summary.get("mean_exact_match")
        recall = _get_retrieval_at_k(run, "recall_at_k", kk)
        latency = None
        if isinstance(ts.get("avg_query_embed_ms"), (int, float)) and isinstance(
            ts.get("avg_dense_retrieval_ms"), (int, float)
        ):
            latency = float(ts.get("avg_query_embed_ms", 0.0)) + float(ts.get("avg_dense_retrieval_ms", 0.0)) + float(
                ts.get("avg_rerank_ms", 0.0)
            ) + float(ts.get("avg_generation_ms", 0.0))
        score = None
        if isinstance(f1, (int, float)) and isinstance(latency, (int, float)) and latency > 0:
            score = float(f1) / math.log1p(float(latency))
        rows.append(
            {
                "Dataset": dataset_label(run.manifest),
                "Model": model_row_label(run.manifest, run.retrieval_metrics),
                f"Recall@{kk}": recall,
                "EM": em,
                "F1": f1,
                "AvgTotalMs": latency,
                "F1_over_log(1+LatencyMs)": score,
            }
        )
    return rows


def build_error_analysis_rows(runs: list[LoadedRun], top_n: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        if run.kind != "rag" or not run.per_query_rows:
            continue
        low = sorted(
            [r for r in run.per_query_rows if isinstance(r.get("f1"), (int, float))],
            key=lambda r: float(r.get("f1") or 0.0),
        )[:top_n]
        for r in low:
            rows.append(
                {
                    "Dataset": dataset_label(run.manifest),
                    "Model": model_row_label(run.manifest, run.retrieval_metrics),
                    "QueryId": r.get("query_id"),
                    "F1": r.get("f1"),
                    "ExactMatch": r.get("exact_match"),
                    "SupportRecall": r.get("support_recall"),
                    "Question": r.get("question"),
                    "Answer": r.get("generated_answer"),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in keys})


def _write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _write_md(path: Path, rows: list[dict[str, Any]], title: str) -> None:
    if not rows:
        path.write_text(f"# {title}\n\n(empty)\n", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    lines = [f"# {title}", "", "| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_table_bundle(
    base: Path,
    stem: str,
    rows: list[dict[str, Any]],
    *,
    save_csv: bool = True,
    save_json: bool = True,
    save_markdown: bool = True,
    save_latex: bool = False,
) -> None:
    if save_csv:
        _write_csv(base / f"{stem}.csv", rows)
    if save_json:
        _write_json(base / f"{stem}.json", rows)
    if save_markdown:
        _write_md(base / f"{stem}.md", rows, stem.replace("_", " ").title())
    if save_latex and rows:
        keys = list(rows[0].keys())
        body = [[row.get(k, "") for k in keys] for row in rows]
        tex = rows_to_latex_tabular(keys, body, caption=stem)
        (base / f"{stem}.tex").write_text(tex + "\n", encoding="utf-8")


def export_report_bundle(
    run_dirs: list[str | Path],
    out_dir: Path,
    *,
    k: int | None = None,
    save_csv: bool = True,
    save_json: bool = True,
    save_markdown: bool = True,
    save_latex: bool = False,
) -> dict[str, Any]:
    """Load runs and write all standard tables under ``out_dir``."""

    runs = [load_run_directory(p) for p in run_dirs]
    warns = compare_runs_warn(runs)
    kk = k
    if kk is None and runs:
        kk = _k_from_run(runs[0].manifest, runs[0].summary)

    write_table_bundle(
        out_dir,
        "retrieval_comparison",
        build_retrieval_comparison_rows(runs, kk),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "generation_comparison",
        build_generation_comparison_rows(runs, kk),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "combined_summary",
        build_combined_summary_rows(runs, kk),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "ablation_table",
        build_ablation_rows(runs),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "runtime_table",
        build_runtime_rows(runs),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    hp = build_hotpot_support_rows(runs)
    if hp:
        write_table_bundle(
            out_dir,
            "support_facts_table",
            hp,
            save_csv=save_csv,
            save_json=save_json,
            save_markdown=save_markdown,
            save_latex=save_latex,
        )
    write_table_bundle(
        out_dir,
        "seed_summary",
        build_seed_summary_rows(runs, kk),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "significance_table",
        build_significance_rows(runs),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "latency_quality_tradeoff",
        build_latency_quality_rows(runs, kk),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )
    write_table_bundle(
        out_dir,
        "error_analysis_samples",
        build_error_analysis_rows(runs, top_n=10),
        save_csv=save_csv,
        save_json=save_json,
        save_markdown=save_markdown,
        save_latex=save_latex,
    )

    report_md = out_dir / "REPORT.md"
    lines = [
        "# Q-RAG comparison report",
        "",
        f"Runs: {len(runs)}",
        "",
    ]
    if warns:
        lines.append("## Warnings")
        for w in warns:
            lines.append(f"- {w}")
        lines.append("")
    lines.append(
        "Tables written: retrieval_comparison, generation_comparison, combined_summary, "
        "ablation_table, runtime_table, seed_summary, significance_table, "
        "latency_quality_tradeoff, error_analysis_samples."
    )
    report_md.write_text("\n".join(lines), encoding="utf-8")

    return {"warnings": warns, "out_dir": str(out_dir.resolve()), "k_used": kk}


def qualitative_examples(
    results_jsonl: Path,
    *,
    baseline_results_jsonl: Path | None = None,
    n: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load per-query JSONL and pick examples (best correct, worst failures)."""

    rows: list[dict[str, Any]] = []
    with results_jsonl.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    base_map: dict[str, dict[str, Any]] = {}
    if baseline_results_jsonl and baseline_results_jsonl.is_file():
        with baseline_results_jsonl.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                base_map[str(r.get("query_id"))] = r

    scored = [r for r in rows if r.get("gold_answer_references")]
    by_f1 = sorted(scored, key=lambda x: float(x.get("f1") or 0), reverse=True)
    top_correct = by_f1[: max(1, n // 4)]
    by_f1_low = sorted(scored, key=lambda x: float(x.get("f1") or 0))
    failures = by_f1_low[: max(1, n // 4)]

    delta_rows: list[dict[str, Any]] = []
    if base_map:
        for r in rows:
            qid = str(r.get("query_id"))
            b = base_map.get(qid)
            if not b:
                continue
            delta_rows.append(
                {
                    "query_id": qid,
                    "f1_delta": float(r.get("f1") or 0) - float(b.get("f1") or 0),
                    "row": r,
                    "baseline": b,
                }
            )
        delta_rows.sort(key=lambda x: x["f1_delta"], reverse=True)
    wins = [x["row"] for x in delta_rows[: max(1, n // 4)]]
    losses = [x["row"] for x in sorted(delta_rows, key=lambda x: x["f1_delta"])[: max(1, n // 4)]]

    out: list[dict[str, Any]] = []
    tag = "top_f1"
    for r in top_correct:
        o = dict(r)
        o["_example_tag"] = tag
        out.append(o)
    tag = "low_f1"
    for r in failures:
        o = dict(r)
        o["_example_tag"] = tag
        out.append(o)
    for r in wins:
        o = dict(r)
        o["_example_tag"] = "win_vs_baseline_f1"
        out.append(o)
    for r in losses:
        o = dict(r)
        o["_example_tag"] = "loss_vs_baseline_f1"
        out.append(o)
    return out, delta_rows


def write_qualitative_bundle(
    results_jsonl: Path,
    out_dir: Path,
    *,
    baseline_results_jsonl: Path | None = None,
    n: int = 20,
) -> None:
    examples, _ = qualitative_examples(
        results_jsonl,
        baseline_results_jsonl=baseline_results_jsonl,
        n=n,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    p_jsonl = out_dir / "qualitative_examples.jsonl"
    with p_jsonl.open("w", encoding="utf-8") as f:
        for r in examples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = ["# Qualitative examples", ""]
    for r in examples[:50]:
        lines.append(f"## {r.get('query_id')} ({r.get('_example_tag')})")
        lines.append("")
        lines.append(f"**Q:** {r.get('question')}")
        lines.append("")
        lines.append(f"**Answer:** {r.get('generated_answer')}")
        lines.append("")
        lines.append(f"**Gold:** {r.get('gold_answer_references')}")
        lines.append("")
    (out_dir / "qualitative_examples.md").write_text("\n".join(lines), encoding="utf-8")

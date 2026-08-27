"""Generate report figures from existing comparison CSV tables.

Usage:
    python scripts/generate_report_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORTS_ROOT = ROOT / "artifacts" / "reports"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value is None or value == "":
        return 0.0
    return float(value)


def _slug(dataset_dir: str) -> str:
    return dataset_dir.replace(" ", "_").lower()


def _plot_combined_summary(dataset_dir: Path, out_dir: Path) -> None:
    rows = _read_csv_rows(dataset_dir / "combined_summary.csv")
    if not rows:
        return

    models = [r["Model"] for r in rows]
    f1 = [_to_float(r, "F1") for r in rows]
    em = [_to_float(r, "EM") for r in rows]
    faith = [_to_float(r, "Faithfulness") for r in rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = list(range(len(models)))
    w = 0.25
    ax.bar([i - w for i in x], f1, width=w, label="F1")
    ax.bar(x, em, width=w, label="EM")
    ax.bar([i + w for i in x], faith, width=w, label="Faithfulness")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"{rows[0]['Dataset']}: Generation Quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{_slug(dataset_dir.name)}_generation_quality.png", dpi=180)
    plt.close(fig)


def _plot_retrieval(dataset_dir: Path, out_dir: Path) -> None:
    rows = _read_csv_rows(dataset_dir / "retrieval_comparison.csv")
    if not rows:
        return

    models = [r["Model"] for r in rows]
    recall = [_to_float(r, "Recall@10") for r in rows]
    mrr = [_to_float(r, "MRR@10") for r in rows]
    ndcg = [_to_float(r, "nDCG@10") for r in rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = list(range(len(models)))
    w = 0.25
    ax.bar([i - w for i in x], recall, width=w, label="Recall@10")
    ax.bar(x, mrr, width=w, label="MRR@10")
    ax.bar([i + w for i in x], ndcg, width=w, label="nDCG@10")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{rows[0]['Dataset']}: Retrieval Metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{_slug(dataset_dir.name)}_retrieval_metrics.png", dpi=180)
    plt.close(fig)


def _plot_latency_tradeoff(dataset_dir: Path, out_dir: Path) -> None:
    summary_rows = _read_csv_rows(dataset_dir / "combined_summary.csv")
    runtime_rows = _read_csv_rows(dataset_dir / "runtime_table.csv")
    if not summary_rows or not runtime_rows:
        return

    f1_by_model = {r["Model"]: _to_float(r, "F1") for r in summary_rows}
    latency_by_model = {r["Model"]: _to_float(r, "AvgRetrievalMs") for r in runtime_rows}

    models = [m for m in f1_by_model if m in latency_by_model]
    if not models:
        return

    x = [latency_by_model[m] for m in models]
    y = [f1_by_model[m] for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=80)
    for m, xv, yv in zip(models, x, y):
        ax.annotate(m, (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Avg Retrieval Latency (ms)")
    ax.set_ylabel("F1")
    ax.set_title(f"{summary_rows[0]['Dataset']}: F1 vs Latency")
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / f"{_slug(dataset_dir.name)}_f1_vs_latency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    out_dir = REPORTS_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dirs = [REPORTS_ROOT / "natural_questions", REPORTS_ROOT / "hotpotqa"]
    for ddir in dataset_dirs:
        if not ddir.is_dir():
            continue
        _plot_combined_summary(ddir, out_dir)
        _plot_retrieval(ddir, out_dir)
        _plot_latency_tradeoff(ddir, out_dir)
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()

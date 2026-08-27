"""Stress-test utilities for reranking robustness diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_stress_report(per_query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate diagnostics for failure modes where ranking improves but QA drops."""

    if not per_query_rows:
        return {}
    latency = [float(r.get("rerank_ms") or 0.0) for r in per_query_rows]
    uniq_docs = [float(r.get("unique_source_docs_in_top_k") or 0.0) for r in per_query_rows]
    failures = [
        r
        for r in per_query_rows
        if (float(r.get("quantum_scores", [0.0])[0] if r.get("quantum_scores") else 0.0) > 0.0)
        and (float(r.get("f1") or 0.0) < 0.2)
    ]
    return {
        "num_queries": len(per_query_rows),
        "avg_rerank_ms": sum(latency) / max(1, len(latency)),
        "avg_unique_source_docs_in_top_k": sum(uniq_docs) / max(1, len(uniq_docs)),
        "failure_case_count": len(failures),
        "failure_cases_sample": [
            {
                "query_id": r.get("query_id"),
                "f1": r.get("f1"),
                "retrieval_mode": r.get("retrieval_mode"),
            }
            for r in failures[:30]
        ],
    }


def write_stress_report(path: Path, per_query_rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_stress_report(per_query_rows), indent=2), encoding="utf-8")

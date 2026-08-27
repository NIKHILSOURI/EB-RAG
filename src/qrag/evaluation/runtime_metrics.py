"""Timing aggregates for experiment reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryTimingMs:
    """Per-query latency breakdown (milliseconds)."""

    query_embed_ms: float = 0.0
    dense_retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0

    def retrieval_total_ms(self) -> float:
        return self.query_embed_ms + self.dense_retrieval_ms + self.rerank_ms

    def to_dict(self) -> dict[str, float]:
        return {
            "query_embed_ms": self.query_embed_ms,
            "dense_retrieval_ms": self.dense_retrieval_ms,
            "rerank_ms": self.rerank_ms,
            "generation_ms": self.generation_ms,
            "retrieval_total_ms": self.retrieval_total_ms(),
        }


@dataclass
class RunTimingSummary:
    """Aggregated timings over a run."""

    num_queries: int
    avg_query_embed_ms: float
    avg_dense_retrieval_ms: float
    avg_rerank_ms: float
    avg_generation_ms: float
    total_wall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_queries": self.num_queries,
            "avg_query_embed_ms": self.avg_query_embed_ms,
            "avg_dense_retrieval_ms": self.avg_dense_retrieval_ms,
            "avg_rerank_ms": self.avg_rerank_ms,
            "avg_generation_ms": self.avg_generation_ms,
            "total_wall_ms": self.total_wall_ms,
        }


def summarize_timings(rows: list[dict[str, Any]]) -> RunTimingSummary | None:
    """Build summary from per-query records containing timing keys."""

    if not rows:
        return None
    n = len(rows)
    keys = (
        "query_embed_ms",
        "dense_retrieval_ms",
        "rerank_ms",
        "generation_ms",
    )
    sums = {k: 0.0 for k in keys}
    total = 0.0
    for r in rows:
        for k in keys:
            v = r.get(k)
            if v is None:
                # Backward compatibility for older result rows.
                if k == "rerank_ms":
                    v = r.get("rerank_time_ms")
                elif k == "generation_ms":
                    v = r.get("generation_time_ms")
            if isinstance(v, (int, float)):
                sums[k] += float(v)
        tv = r.get("total_query_ms")
        if isinstance(tv, (int, float)):
            total += float(tv)
    return RunTimingSummary(
        num_queries=n,
        avg_query_embed_ms=sums["query_embed_ms"] / n,
        avg_dense_retrieval_ms=sums["dense_retrieval_ms"] / n,
        avg_rerank_ms=sums["rerank_ms"] / n,
        avg_generation_ms=sums["generation_ms"] / n,
        total_wall_ms=total if total > 0 else sum(sums.values()),
    )

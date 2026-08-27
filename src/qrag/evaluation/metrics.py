"""Backward-compatible re-exports of retrieval metrics. Prefer ``retrieval_metrics``."""

from __future__ import annotations

from qrag.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    hit_rate_at_k,
    mean_hit_rate_at_k,
    mean_ndcg_at_k,
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

__all__ = [
    "aggregate_retrieval_metrics",
    "hit_rate_at_k",
    "mean_hit_rate_at_k",
    "mean_ndcg_at_k",
    "mean_precision_at_k",
    "mean_recall_at_k",
    "mean_reciprocal_rank_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
]

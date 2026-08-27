"""Ranked retrieval metrics at cutoff ``k`` (Recall, MRR, nDCG, Precision, Hit Rate)."""

from __future__ import annotations

import math
from collections.abc import Iterable


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """``|R ∩ top_k| / |R|``; 0 if ``R`` empty."""

    if not relevant_ids:
        return 0.0
    topk = set(retrieved_ids[:k])
    return len(relevant_ids & topk) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """``|R ∩ top_k| / k``; context precision for chunk gold ids."""

    if k <= 0:
        return 0.0
    topk = set(retrieved_ids[:k])
    return len(relevant_ids & topk) / float(k)


def hit_rate_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Binary: 1 if at least one relevant id appears in top-``k``, else 0."""

    if not relevant_ids or k <= 0:
        return 0.0
    topk = set(retrieved_ids[:k])
    return 1.0 if (relevant_ids & topk) else 0.0


def reciprocal_rank_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Inverse rank of first relevant hit within top-``k``."""

    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def _dcg(relevance: list[int], k: int) -> float:
    rel = relevance[:k]
    return sum(r / math.log2(i + 2) for i, r in enumerate(rel))


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Binary nDCG@k."""

    rel_flags = [1 if cid in relevant_ids else 0 for cid in retrieved_ids[:k]]
    dcg = _dcg(rel_flags, k)
    num_ideal = min(len(relevant_ids), k)
    ideal = [1] * num_ideal + [0] * (k - num_ideal)
    idcg = _dcg(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def mean_recall_at_k(
    rankings: Iterable[list[str]],
    gold_sets: Iterable[set[str] | frozenset[str]],
    k: int,
) -> float:
    scores: list[float] = []
    for retrieved, gold in zip(rankings, gold_sets, strict=True):
        if not gold:
            continue
        scores.append(recall_at_k(retrieved, gold, k))
    return _mean(scores)


def mean_reciprocal_rank_at_k(
    rankings: Iterable[list[str]],
    gold_sets: Iterable[set[str] | frozenset[str]],
    k: int,
) -> float:
    scores: list[float] = []
    for retrieved, gold in zip(rankings, gold_sets, strict=True):
        if not gold:
            continue
        scores.append(reciprocal_rank_at_k(retrieved, gold, k))
    return _mean(scores)


def mean_ndcg_at_k(
    rankings: Iterable[list[str]],
    gold_sets: Iterable[set[str] | frozenset[str]],
    k: int,
) -> float:
    scores: list[float] = []
    for retrieved, gold in zip(rankings, gold_sets, strict=True):
        if not gold:
            continue
        scores.append(ndcg_at_k(retrieved, gold, k))
    return _mean(scores)


def mean_precision_at_k(
    rankings: Iterable[list[str]],
    gold_sets: Iterable[set[str] | frozenset[str]],
    k: int,
) -> float:
    scores: list[float] = []
    for retrieved, gold in zip(rankings, gold_sets, strict=True):
        if not gold:
            continue
        scores.append(precision_at_k(retrieved, gold, k))
    return _mean(scores)


def mean_hit_rate_at_k(
    rankings: Iterable[list[str]],
    gold_sets: Iterable[set[str] | frozenset[str]],
    k: int,
) -> float:
    scores: list[float] = []
    for retrieved, gold in zip(rankings, gold_sets, strict=True):
        if not gold:
            continue
        scores.append(hit_rate_at_k(retrieved, gold, k))
    return _mean(scores)


def aggregate_retrieval_metrics(
    rankings: list[list[str]],
    gold_sets: list[frozenset[str]],
    ks: list[int],
) -> dict[str, dict[int, float]]:
    """Macro averages per cutoff ``k`` for all standard retrieval metrics."""

    out: dict[str, dict[int, float]] = {
        "recall_at_k": {},
        "mrr_at_k": {},
        "ndcg_at_k": {},
        "precision_at_k": {},
        "hit_rate_at_k": {},
    }
    for k in ks:
        out["recall_at_k"][k] = mean_recall_at_k(rankings, gold_sets, k)
        out["mrr_at_k"][k] = mean_reciprocal_rank_at_k(rankings, gold_sets, k)
        out["ndcg_at_k"][k] = mean_ndcg_at_k(rankings, gold_sets, k)
        out["precision_at_k"][k] = mean_precision_at_k(rankings, gold_sets, k)
        out["hit_rate_at_k"][k] = mean_hit_rate_at_k(rankings, gold_sets, k)
    return out

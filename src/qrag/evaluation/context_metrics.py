"""Context precision / recall (chunk-level with gold chunk ids)."""

from __future__ import annotations

from qrag.evaluation.retrieval_metrics import precision_at_k, recall_at_k


def context_precision_at_k(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Fraction of top-``k`` slots that are gold chunks."""

    return precision_at_k(retrieved_chunk_ids, gold_chunk_ids, k)


def context_recall_at_k(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Fraction of gold chunks retrieved in top-``k`` (same as recall@k for chunks)."""

    return recall_at_k(retrieved_chunk_ids, gold_chunk_ids, k)

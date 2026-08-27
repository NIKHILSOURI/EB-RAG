"""HotpotQA supporting-facts metrics at paragraph/title granularity (approximation).

Gold comes from official ``supporting_facts`` paragraph **titles** stored in query
metadata as ``supporting_fact_titles``. Retrieved evidence is approximated by the
set of ``document_title`` fields on retrieved **chunks** (see chunking: copied
from the Hotpot paragraph title).

This is **not** sentence-level supporting-facts F1; it is title/paragraph-level
alignment between retrieved chunks and gold supporting paragraphs.
"""

from __future__ import annotations

from dataclasses import dataclass

from qrag.data.schemas import Chunk


@dataclass(frozen=True)
class SupportFactsScores:
    """Precision / recall / F1 over supporting paragraph titles."""

    precision: float
    recall: float
    f1: float
    predicted_titles: frozenset[str]
    gold_titles: frozenset[str]
    approximation: str = "paragraph_title_overlap"


def titles_from_retrieved_chunks(
    retrieved_chunk_ids: list[str],
    chunks_by_id: dict[str, Chunk],
) -> set[str]:
    """Unique document (paragraph) titles from retrieved chunks."""

    titles: set[str] = set()
    for cid in retrieved_chunk_ids:
        ch = chunks_by_id.get(cid)
        if ch is None:
            continue
        t = ch.metadata.get("document_title")
        if isinstance(t, str) and t.strip():
            titles.add(t.strip())
    return titles


def supporting_facts_prf(
    retrieved_chunk_ids: list[str],
    chunks_by_id: dict[str, Chunk],
    gold_supporting_titles: list[str] | set[str] | frozenset[str] | None,
) -> SupportFactsScores | None:
    """Paragraph-title precision / recall / F1 vs supporting facts.

    Returns:
        ``None`` if there is no gold title set.
    """

    gold: set[str] = set()
    if gold_supporting_titles:
        gold = {str(x).strip() for x in gold_supporting_titles if str(x).strip()}
    if not gold:
        return None

    pred = titles_from_retrieved_chunks(retrieved_chunk_ids, chunks_by_id)
    inter = pred & gold
    p = len(inter) / len(pred) if pred else 0.0
    r = len(inter) / len(gold) if gold else 0.0
    if p + r <= 0:
        f1 = 0.0
    else:
        f1 = 2 * p * r / (p + r)
    return SupportFactsScores(
        precision=p,
        recall=r,
        f1=f1,
        predicted_titles=frozenset(pred),
        gold_titles=frozenset(gold),
    )


def joint_answer_support_placeholder() -> dict[str, str]:
    """Reserved hook for a future joint answer--support score."""

    return {
        "status": "not_implemented",
        "note": "Joint answer-support score is not implemented; use answer EM/F1 and support F1 separately.",
    }

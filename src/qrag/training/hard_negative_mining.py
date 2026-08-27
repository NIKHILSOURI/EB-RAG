"""Hard-negative mining with reproducible export for reranker training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qrag.data.gold_utils import reference_answers_from_query
from qrag.data.schemas import Chunk, QueryExample
from qrag.models.dense_retriever import DenseRetriever


@dataclass(frozen=True)
class MinedExample:
    query_id: str
    positive_chunk_ids: list[str]
    hard_negative_chunk_ids: list[str]
    random_negative_chunk_ids: list[str]


def _answer_in_text(answers: list[str], text: str) -> bool:
    t = text.lower()
    for a in answers:
        aa = str(a).strip().lower()
        if aa and aa in t:
            return True
    return False


def mine_hard_negatives(
    queries: list[QueryExample],
    query_embeddings: np.ndarray,
    chunk_id_list: list[str],
    chunks_by_id: dict[str, Chunk],
    retriever: DenseRetriever,
    *,
    candidate_pool: int,
    hard_negatives_per_query: int,
    random_negatives_per_query: int,
    answer_aware: bool,
    rng: np.random.Generator,
) -> list[MinedExample]:
    """Mine dense hard negatives and answer-aware positives from shortlist."""

    id_set = set(chunk_id_list)
    out: list[MinedExample] = []
    for q, qv in zip(queries, query_embeddings, strict=True):
        if not q.gold_chunk_ids:
            continue
        shortlist = retriever.retrieve_from_embedding(qv, int(candidate_pool))
        shortlist_ids = [h.chunk_id for h in shortlist if h.chunk_id in id_set]
        gold = set(q.gold_chunk_ids)
        answers = reference_answers_from_query(q) if answer_aware else []
        positives = [cid for cid in shortlist_ids if cid in gold]
        if answer_aware and answers:
            answer_pos = [
                cid
                for cid in positives
                if _answer_in_text(answers, chunks_by_id.get(cid, Chunk("", "", "", 0, 0, {})).text)
            ]
            if answer_pos:
                positives = answer_pos
        if not positives:
            positives = sorted(gold)[:1]

        hard = [cid for cid in shortlist_ids if cid not in gold][: int(hard_negatives_per_query)]
        non_gold = [cid for cid in chunk_id_list if cid not in gold and cid not in set(hard)]
        rng.shuffle(non_gold)
        rnd = non_gold[: int(random_negatives_per_query)]
        out.append(
            MinedExample(
                query_id=q.query_id,
                positive_chunk_ids=positives,
                hard_negative_chunk_ids=hard,
                random_negative_chunk_ids=rnd,
            )
        )
    return out


def save_mined_examples_jsonl(path: Path, rows: list[MinedExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "query_id": r.query_id,
                        "positive_chunk_ids": r.positive_chunk_ids,
                        "hard_negative_chunk_ids": r.hard_negative_chunk_ids,
                        "random_negative_chunk_ids": r.random_negative_chunk_ids,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

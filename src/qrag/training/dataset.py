"""Hard-negative training examples from dense retrieval over a FAISS index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from qrag.data.schemas import QueryExample
from qrag.models.dense_retriever import DenseRetriever
from qrag.training.hard_negative_mining import MinedExample


@dataclass(frozen=True)
class ProjectionTrainingExample:
    """One row of supervision: query vector, positive chunk vector, negative vectors."""

    query_embedding: np.ndarray
    positive_embedding: np.ndarray
    negative_embeddings: np.ndarray


def _row_index_map(id_list: list[str]) -> dict[str, int]:
    return {cid: i for i, cid in enumerate(id_list)}


def _embedding_row(mat: np.ndarray, chunk_id: str, lookup: dict[str, int]) -> np.ndarray:
    return mat[lookup[chunk_id]].copy()


def build_projection_training_dataset(
    queries: list[QueryExample],
    query_embeddings: np.ndarray,
    chunk_vectors: np.ndarray,
    chunk_id_list: list[str],
    retriever: DenseRetriever,
    *,
    candidate_pool: int,
    num_negatives: int,
    rng: np.random.Generator | None = None,
    mined_examples: list[MinedExample] | None = None,
) -> list[ProjectionTrainingExample]:
    """Mine hard negatives from FAISS top-``candidate_pool`` (excluding positives).

    Args:
        queries: Gold-labeled queries (``gold_chunk_ids`` required).
        query_embeddings: ``[len(queries), D]`` aligned with ``queries`` order.
        chunk_vectors: ``[num_chunks, D]`` aligned with ``chunk_id_list``.
        chunk_id_list: Chunk ids for each row in ``chunk_vectors``.
        retriever: Dense retriever over the same vectors / index.
        candidate_pool: FAISS shortlist size per query.
        num_negatives: Target negatives per example (padded via random non-gold if needed).
        rng: Optional RNG for random negative padding.

    Returns:
        List of training examples (queries without gold are skipped).
    """

    if len(queries) != query_embeddings.shape[0]:
        raise ValueError("queries and query_embeddings length mismatch")
    if len(chunk_id_list) != chunk_vectors.shape[0]:
        raise ValueError("chunk_id_list must match chunk_vectors rows")

    rng = rng or np.random.default_rng(0)
    lookup = _row_index_map(chunk_id_list)
    all_indices = np.arange(chunk_vectors.shape[0], dtype=np.int64)

    examples: list[ProjectionTrainingExample] = []

    mined_map = {m.query_id: m for m in (mined_examples or [])}
    for qobj, qvec in zip(queries, query_embeddings, strict=True):
        if not qobj.gold_chunk_ids:
            continue
        mined = mined_map.get(qobj.query_id)
        if mined is None:
            hits = retriever.retrieve_from_embedding(qvec, candidate_pool)
            hit_ids = [h.chunk_id for h in hits]
            pos_ids = [cid for cid in hit_ids if cid in qobj.gold_chunk_ids]
            if not pos_ids:
                pos_ids = [min(qobj.gold_chunk_ids, key=str)]
            neg_ids: list[str] = []
            for cid in hit_ids:
                if cid in qobj.gold_chunk_ids:
                    continue
                neg_ids.append(cid)
                if len(neg_ids) >= num_negatives:
                    break
        else:
            pos_ids = list(mined.positive_chunk_ids) or [min(qobj.gold_chunk_ids, key=str)]
            neg_ids = list(mined.hard_negative_chunk_ids) + list(mined.random_negative_chunk_ids)

        gold_set = set(qobj.gold_chunk_ids)
        if len(neg_ids) < num_negatives:
            pool = [chunk_id_list[i] for i in all_indices if chunk_id_list[i] not in gold_set]
            rng.shuffle(pool)
            for cid in pool:
                if cid in neg_ids or cid in gold_set:
                    continue
                neg_ids.append(cid)
                if len(neg_ids) >= num_negatives:
                    break

        if not neg_ids:
            continue

        while len(neg_ids) < num_negatives:
            neg_ids.append(neg_ids[-1])

        neg_ids = neg_ids[:num_negatives]

        neg_mat = np.stack([_embedding_row(chunk_vectors, nid, lookup) for nid in neg_ids], axis=0)
        for pos_id in pos_ids:
            pos_row = _embedding_row(chunk_vectors, pos_id, lookup)
            examples.append(
                ProjectionTrainingExample(
                    query_embedding=qvec.astype(np.float32, copy=False),
                    positive_embedding=pos_row.astype(np.float32, copy=False),
                    negative_embeddings=neg_mat.astype(np.float32, copy=False),
                )
            )

    return examples


class ProjectionTensorDataset(Dataset):
    """Torch dataset wrapping :func:`build_projection_training_dataset` output."""

    def __init__(self, rows: list[ProjectionTrainingExample]) -> None:
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self._rows[idx]
        return {
            "query": torch.from_numpy(ex.query_embedding),
            "positive": torch.from_numpy(ex.positive_embedding),
            "negatives": torch.from_numpy(ex.negative_embeddings),
        }

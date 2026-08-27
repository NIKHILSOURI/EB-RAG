"""Dense vector retriever over a FAISS index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qrag.embeddings.base import BaseEmbedder
from qrag.index.faiss_index import FAISSIndex


@dataclass(frozen=True)
class RetrievalHit:
    """Single ranked retrieval result at chunk granularity."""

    chunk_id: str
    score: float
    rank: int
    score_breakdown: dict[str, float] | None = None


class DenseRetriever:
    """Cosine similarity retrieval via normalized inner product."""

    def __init__(
        self,
        index: FAISSIndex,
        embedder: BaseEmbedder,
        id_list: list[str],
    ) -> None:
        """Args:
            index: Trained FAISS index (row ``i`` corresponds to ``id_list[i]``).
            embedder: Encoder for queries.
            id_list: Chunk ids aligned with index vectors.
        """

        self._index = index
        self._embedder = embedder
        self._id_list = list(id_list)

    @property
    def id_list(self) -> list[str]:
        return list(self._id_list)

    def retrieve(self, query: str, top_k: int) -> list[RetrievalHit]:
        """Embed ``query`` and return ranked chunk hits."""

        qe = self._embedder.embed_queries([query])[0]
        return self.retrieve_from_embedding(qe, top_k)

    def retrieve_from_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[RetrievalHit]:
        """Search using a precomputed query vector."""

        scores, idx = self._index.search(query_embedding, top_k)
        hits: list[RetrievalHit] = []
        for rank, (s, i) in enumerate(zip(scores, idx, strict=True), start=1):
            if i < 0:
                continue
            chunk_id = self._id_list[int(i)]
            hits.append(RetrievalHit(chunk_id=chunk_id, score=float(s), rank=rank))
        return hits

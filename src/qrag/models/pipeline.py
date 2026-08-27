"""Unified dense-then-rerank interface (FAISS unchanged; second stage only)."""

from __future__ import annotations

import inspect
import time
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from qrag.models.diversity_selector import DiversitySelectorConfig, select_diverse_hits
from qrag.models.dense_retriever import DenseRetriever, RetrievalHit

if TYPE_CHECKING:
    pass


@runtime_checkable
class CandidateReranker(Protocol):
    """Second-stage model that rescores FAISS shortlists."""

    def rerank_dense_hits(
        self,
        query_embedding: np.ndarray,
        hits: list[RetrievalHit],
        doc_embeddings: np.ndarray,
        *,
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """Return hits reordered by the reranker; scores and ranks updated."""
        ...


class DenseRerankPipeline:
    """``retrieve_from_query_embedding`` → dense top-N, optional rerank, top-k.

    Implements the unified contract: one query embedding in, ranked chunk hits out.
    """

    def __init__(
        self,
        dense: DenseRetriever,
        *,
        chunk_vectors: np.ndarray,
        id_to_row: dict[str, int],
        chunk_text_by_id: dict[str, str] | None = None,
        reranker: CandidateReranker | None,
        candidate_pool: int,
        rerank_pool: int | None = None,
        final_top_k: int,
        diversity: DiversitySelectorConfig | None = None,
        chunk_to_doc_id: dict[str, str] | None = None,
        stress_enabled: bool = False,
        stress_noise_fraction: float = 0.0,
        stress_noise_candidates: int = 0,
        stress_seed: int = 42,
    ) -> None:
        self._dense = dense
        self._chunk_vectors = chunk_vectors
        self._id_to_row = id_to_row
        self._chunk_text_by_id = chunk_text_by_id or {}
        self._reranker = reranker
        self._pool = int(candidate_pool)
        self._rerank_pool = int(rerank_pool) if rerank_pool is not None else int(candidate_pool)
        self._k = int(final_top_k)
        self._diversity = diversity or DiversitySelectorConfig(enabled=False)
        self._chunk_to_doc_id = chunk_to_doc_id or {}
        self._stress_enabled = bool(stress_enabled)
        self._stress_noise_fraction = float(stress_noise_fraction)
        self._stress_noise_candidates = int(stress_noise_candidates)
        self._rng = np.random.default_rng(int(stress_seed))
        # Cache whether the reranker accepts chunk_to_doc_id (avoid per-query inspect)
        self._reranker_accepts_doc_map = (
            reranker is not None
            and "chunk_to_doc_id" in inspect.signature(reranker.rerank_dense_hits).parameters
        )

    def _inject_noise(self, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        if not self._stress_enabled or self._stress_noise_fraction <= 0.0:
            return hits
        n = len(hits)
        if n <= 1:
            return hits
        replace_n = int(max(0, min(n, round(n * self._stress_noise_fraction))))
        if replace_n <= 0:
            return hits
        keys = list(self._id_to_row.keys())
        if self._stress_noise_candidates > 0:
            keys = keys[: min(len(keys), self._stress_noise_candidates)]
        if not keys:
            return hits
        out = list(hits)
        target_positions = self._rng.choice(n, size=replace_n, replace=False)
        for pos in target_positions:
            cand = keys[int(self._rng.integers(0, len(keys)))]
            out[int(pos)] = RetrievalHit(chunk_id=str(cand), score=-1e6, rank=int(pos) + 1)
        return out

    @property
    def reranker(self) -> CandidateReranker | None:
        return self._reranker

    def retrieve_from_query_embedding(self, query_embedding: np.ndarray) -> list[RetrievalHit]:
        """Dense retrieval over ``candidate_pool``, then optional rerank to ``final_top_k``."""

        return self.retrieve_from_query_embedding_profiled(query_embedding)[0]

    def retrieve_from_query_embedding_profiled(
        self,
        query_embedding: np.ndarray,
        *,
        query_text: str | None = None,
        candidate_texts: list[str] | None = None,
    ) -> tuple[list[RetrievalHit], dict[str, float]]:
        """Same as ``retrieve_from_query_embedding`` plus timing (milliseconds)."""

        t0 = time.perf_counter()
        hits = self._dense.retrieve_from_embedding(query_embedding, self._pool)
        hits = self._inject_noise(hits)
        t_dense = (time.perf_counter() - t0) * 1000.0
        if self._reranker is None:
            out = hits[: self._k]
            return out, {"dense_retrieval_ms": t_dense, "rerank_ms": 0.0}
        t1 = time.perf_counter()
        shortlist = hits[: max(1, min(self._rerank_pool, len(hits)))]
        idx = np.array([self._id_to_row[h.chunk_id] for h in shortlist], dtype=np.int64)
        rows = self._chunk_vectors[idx]
        if (
            query_text is not None
            and (candidate_texts is not None or self._chunk_text_by_id)
            and hasattr(self._reranker, "rerank_dense_hits_text")
        ):
            c_texts = candidate_texts
            if c_texts is None:
                c_texts = [self._chunk_text_by_id.get(h.chunk_id, "") for h in shortlist]
            out = self._reranker.rerank_dense_hits_text(
                query_text, shortlist, c_texts, top_k=self._k
            )
        else:
            if self._reranker_accepts_doc_map:
                out = self._reranker.rerank_dense_hits(
                    query_embedding, shortlist, rows,
                    top_k=self._k,
                    chunk_to_doc_id=self._chunk_to_doc_id,
                )
            else:
                out = self._reranker.rerank_dense_hits(
                    query_embedding, shortlist, rows, top_k=self._k
                )
        # Apply classical MMR diversity when enabled and method is "mmr".
        # Quantum interference diversity (method="quantum") is handled
        # internally by QuantumReranker.rerank_dense_hits().
        if self._diversity.enabled and self._diversity.method != "quantum":
            out = select_diverse_hits(
                out,
                id_to_row=self._id_to_row,
                chunk_vectors=self._chunk_vectors,
                chunk_to_doc_id=self._chunk_to_doc_id,
                top_k=self._k,
                lambda_penalty=self._diversity.lambda_penalty,
                max_per_document=self._diversity.max_per_document,
            )
        t_rerank = (time.perf_counter() - t1) * 1000.0
        return out, {
            "dense_retrieval_ms": t_dense,
            "rerank_ms": t_rerank,
            "candidate_pool": float(self._pool),
            "rerank_pool": float(self._rerank_pool),
            "diversity_enabled": 1.0 if self._diversity.enabled else 0.0,
        }

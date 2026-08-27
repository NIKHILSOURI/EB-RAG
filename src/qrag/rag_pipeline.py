"""End-to-end: embed → retrieve → rerank → prompt → generate."""

from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np

from qrag.data.schemas import Chunk
from qrag.embeddings.hf_embedder import HuggingFaceEmbedder
from qrag.generation.base import BaseGenerator
from qrag.models.dense_retriever import RetrievalHit
from qrag.models.pipeline import DenseRerankPipeline
from qrag.prompting.prompt_builder import PromptBuilder


@dataclass
class RagResult:
    """One query outcome: retrieval, prompt, and answer."""

    query_id: str
    query: str
    hits: list[RetrievalHit]
    retrieved_chunk_ids: list[str]
    retrieved_texts: list[str]
    prompt: str
    answer: str
    metadata: dict[str, object] = field(default_factory=dict)


class RagPipeline:
    """Orchestrates dense retrieval, optional rerank, prompt building, and generation."""

    def __init__(
        self,
        *,
        embedder: HuggingFaceEmbedder,
        dense_rerank: DenseRerankPipeline,
        chunks_by_id: dict[str, Chunk],
        prompt_builder: PromptBuilder,
        generator: BaseGenerator,
        retrieval_lock: threading.Lock | None = None,
    ) -> None:
        self._embedder = embedder
        self._dense = dense_rerank
        self._chunks = chunks_by_id
        self._prompt_builder = prompt_builder
        self._generator = generator
        self._retrieval_lock = retrieval_lock

    def retrieve_from_query_embedding(self, query_embedding: np.ndarray) -> list[RetrievalHit]:
        """Expose dense+rerank retrieval only (same as inner pipeline)."""

        return self._dense.retrieve_from_query_embedding(query_embedding)

    def answer_query(
        self,
        query_id: str,
        query: str,
        *,
        extra_meta: dict[str, object] | None = None,
    ) -> RagResult:
        """Full RAG path: embed query → retrieve top-k chunks → prompt → LLM."""

        res, _timing = self.answer_query_profiled(query_id, query, extra_meta=extra_meta)
        return res

    def answer_query_profiled(
        self,
        query_id: str,
        query: str,
        *,
        extra_meta: dict[str, object] | None = None,
    ) -> tuple[RagResult, dict[str, float]]:
        """Like ``answer_query`` but returns per-stage timings in milliseconds."""

        lock_cm = nullcontext() if self._retrieval_lock is None else self._retrieval_lock
        with lock_cm:
            t0 = time.perf_counter()
            qe = self._embedder.embed_queries([query])[0]
            t_embed = (time.perf_counter() - t0) * 1000.0
            hits, prof = self._dense.retrieve_from_query_embedding_profiled(
                qe, query_text=query
            )
            texts: list[str] = []
            ids: list[str] = []
            scores: list[float] = []
            for h in hits:
                ch = self._chunks.get(h.chunk_id)
                t = ch.text if ch is not None else ""
                texts.append(t)
                ids.append(h.chunk_id)
                scores.append(float(h.score))
            prompt = self._prompt_builder.build(query, texts)
        t1 = time.perf_counter()
        answer = self._generator.generate(query, texts)
        t_gen = (time.perf_counter() - t1) * 1000.0
        meta: dict[str, object] = dict(extra_meta or {})
        timing = {
            "query_embed_ms": t_embed,
            "dense_retrieval_ms": prof["dense_retrieval_ms"],
            "rerank_ms": prof["rerank_ms"],
            "generation_ms": t_gen,
            "total_query_ms": t_embed + prof["dense_retrieval_ms"] + prof["rerank_ms"] + t_gen,
        }
        return (
            RagResult(
                query_id=query_id,
                query=query,
                hits=hits,
                retrieved_chunk_ids=ids,
                retrieved_texts=texts,
                prompt=prompt,
                answer=answer,
                metadata=meta,
            ),
            timing,
        )

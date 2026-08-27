"""Sentence-transformers–based dense embedder."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from qrag.embeddings.base import BaseEmbedder
from qrag.utils.third_party_logging import configure_third_party_loggers


class HuggingFaceEmbedder(BaseEmbedder):
    """HF ``SentenceTransformer`` wrapper with batched encoding."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        show_progress: bool = True,
        max_seq_length: int | None = None,
    ) -> None:
        self._model_name = model_name
        self.batch_size = max(1, batch_size)
        self.show_progress = show_progress
        configure_third_party_loggers()
        self._model = SentenceTransformer(model_name)
        self._apply_max_seq_length(max_seq_length)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _apply_max_seq_length(self, max_seq_length: int | None) -> None:
        if max_seq_length is not None:
            self._model.max_seq_length = max_seq_length
            return
        try:
            mod = self._model[0]
        except (KeyError, IndexError, TypeError):
            return
        backbone = getattr(mod, "auto_model", None)
        cfg = getattr(backbone, "config", None) if backbone is not None else None
        pos = getattr(cfg, "max_position_embeddings", None) if cfg is not None else None
        if isinstance(pos, int) and pos > 0:
            self._model.max_seq_length = pos

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode documents in batches; returns ``float32`` numpy array."""

        return self._encode(texts, label="documents")

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        """Encode queries with the same encoder (dense baseline)."""

        return self._encode(queries, label="queries")

    def _encode(self, texts: list[str], *, label: str) -> np.ndarray:
        if not texts:
            dim = self._model.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)

        batches: list[np.ndarray] = []
        n = len(texts)
        iterable = range(0, n, self.batch_size)
        if self.show_progress:
            iterable = tqdm(
                iterable,
                desc=f"Embedding {label}",
                unit="batch",
                leave=False,
            )  # type: ignore[assignment]

        for start in iterable:
            batch = texts[start : start + self.batch_size]
            emb = self._model.encode(
                batch,
                batch_size=len(batch),
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
            batches.append(np.asarray(emb, dtype=np.float32))
        return np.vstack(batches)

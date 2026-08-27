"""FAISS inner-product index with L2-normalized vectors (cosine similarity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSIndex:
    """Flat inner-product index over L2-normalized embeddings."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int = 0

    @property
    def dim(self) -> int:
        return self._dim

    def build_index(self, embeddings: np.ndarray) -> None:
        """Normalize rows to unit length and build ``IndexFlatIP``.

        Args:
            embeddings: 2-D ``float32`` array ``(n, d)``.
        """

        mat = np.asarray(embeddings, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError("embeddings must be 2-D")
        n, d = mat.shape
        if n == 0:
            self._index = None
            self._dim = d
            return
        faiss.normalize_L2(mat)
        index = faiss.IndexFlatIP(d)
        index.add(mat)
        self._index = index
        self._dim = d

    def save_index(self, directory: str | Path, *, extra: dict[str, Any] | None = None) -> None:
        """Write FAISS index and a small JSON sidecar."""

        if self._index is None:
            raise RuntimeError("No index to save (empty embeddings).")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss_path = directory / "index.faiss"
        meta_path = directory / "index_meta.json"
        faiss.write_index(self._index, str(faiss_path))
        payload = {"dim": self._dim, **(extra or {})}
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_index(self, directory: str | Path) -> None:
        """Load index written by :meth:`save_index`."""

        directory = Path(directory)
        faiss_path = directory / "index.faiss"
        if not faiss_path.is_file():
            raise FileNotFoundError(f"FAISS index not found at {faiss_path}")
        self._index = faiss.read_index(str(faiss_path))
        self._dim = self._index.d

    def search(self, query_embedding: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) for the top-``n`` inner products.

        Args:
            query_embedding: Shape ``(d,)`` or ``(1, d)``; normalized if not already.
            top_n: Number of neighbors.

        Returns:
            ``(scores, indices)`` each shape ``(min(top_n, n_vectors),)``.
        """

        if self._index is None or self._index.ntotal == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self._dim:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self._dim}")
        faiss.normalize_L2(q)
        k = min(int(top_n), self._index.ntotal)
        scores, idx = self._index.search(q, k)
        return scores[0].astype(np.float32), idx[0].astype(np.int64)

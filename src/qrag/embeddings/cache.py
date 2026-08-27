"""Disk cache for embedding matrices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class EmbeddingDiskCache:
    """Save/load embedding matrices keyed by chunk order and model name.

    Files written under ``cache_dir``:

    - ``manifest.json`` — metadata and ``chunk_ids`` order
    - ``vectors.npy`` — ``float32`` shape ``(n_chunks, dim)``
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self._manifest_path = self.cache_dir / "manifest.json"
        self._vectors_path = self.cache_dir / "vectors.npy"

    def exists(self) -> bool:
        """Return True if both manifest and vectors are present."""

        return self._manifest_path.is_file() and self._vectors_path.is_file()

    def load_if_valid(self, chunk_ids: list[str], model_name: str) -> np.ndarray | None:
        """Load cached vectors if manifest matches ``chunk_ids`` and ``model_name``."""

        if not self.exists():
            return None
        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_name") != model_name:
            return None
        if manifest.get("chunk_ids") != chunk_ids:
            return None
        return np.load(self._vectors_path)

    def save(self, chunk_ids: list[str], model_name: str, vectors: np.ndarray) -> None:
        """Persist vectors and manifest (overwrites existing cache)."""

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vecs = np.asarray(vectors, dtype=np.float32)
        np.save(self._vectors_path, vecs)
        payload: dict[str, Any] = {
            "model_name": model_name,
            "chunk_ids": chunk_ids,
            "shape": list(vecs.shape),
        }
        self._manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

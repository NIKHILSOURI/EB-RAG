"""Abstract embedder interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    """Protocol for dense encoders used in Phase 1."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode corpus passages/chunks.

        Args:
            texts: Chunk or document strings in corpus order.

        Returns:
            2-D array of shape ``(len(texts), dim)``.
        """

    @abstractmethod
    def embed_queries(self, queries: list[str]) -> np.ndarray:
        """Encode queries (may differ from documents in future phases).

        Args:
            queries: Query strings.

        Returns:
            2-D array of shape ``(len(queries), dim)``.
        """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier for caching."""

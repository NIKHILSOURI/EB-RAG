"""Abstract generator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    """Language model wrapper used after retrieval."""

    @abstractmethod
    def generate(self, query: str, contexts: list[str]) -> str:
        """Produce an answer string from the user query and retrieved passage texts.

        Args:
            query: User question.
            contexts: Top-k chunk texts in retrieval order.

        Returns:
            Model answer (plain text).
        """

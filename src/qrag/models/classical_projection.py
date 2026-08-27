"""Projection + cosine reranking on top-N dense candidates."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from qrag.models.dense_retriever import RetrievalHit
from qrag.models.projection_heads import ProjectionKind, build_projection_head


def _to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(x, dtype=np.float32))
    return t.to(device)


def _normalize_rows(t: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    return F.normalize(t, p=2, dim=-1, eps=eps)


class ProjectionReranker:
    """Apply a shared projection head and cosine similarity to rerank candidates.

    The frozen embedder and FAISS index are unchanged; this class only consumes
    precomputed query/document vectors for the query and a candidate list.
    """

    def __init__(
        self,
        head: nn.Module,
        *,
        device: torch.device | None = None,
    ) -> None:
        self._head = head
        self._device = device or torch.device("cpu")
        self._head.to(self._device)
        self._head.eval()

    @property
    def device(self) -> torch.device:
        return self._device

    @torch.inference_mode()
    def project(self, embeddings: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Project embeddings and L2-normalize rows."""

        if isinstance(embeddings, torch.Tensor):
            t = embeddings.to(self._device, dtype=torch.float32)
        else:
            t = _to_tensor(embeddings, self._device)
        z = self._head(t)
        return _normalize_rows(z)

    @torch.inference_mode()
    def cosine_scores(
        self,
        query_embedding: np.ndarray | torch.Tensor,
        doc_embeddings: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Cosine similarity between one query and ``n`` documents in projected space."""

        q = self.project(
            query_embedding.reshape(1, -1) if query_embedding.ndim == 1 else query_embedding
        )
        if q.shape[0] != 1:
            raise ValueError("cosine_scores supports a single query (batch size 1)")
        d = self.project(doc_embeddings)
        return (d * q).sum(dim=-1)

    @torch.inference_mode()
    def rerank_dense_hits(
        self,
        query_embedding: np.ndarray,
        hits: list[RetrievalHit],
        doc_embeddings: np.ndarray,
        *,
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """Rerank FAISS hits using projected cosine scores.

        Args:
            query_embedding: Dense query vector (same space as ``doc_embeddings``).
            hits: Candidate hits (typically FAISS top-N).
            doc_embeddings: Matrix whose *rows* align with ``hits`` order (same length).
            top_k: Optional cap on returned list (defaults to all ``hits``).

        Returns:
            New ``RetrievalHit`` list sorted by descending projected cosine.
        """

        if not hits:
            return []
        if doc_embeddings.shape[0] != len(hits):
            raise ValueError("doc_embeddings rows must match len(hits)")

        scores_t = self.cosine_scores(query_embedding, doc_embeddings)
        scores = scores_t.detach().cpu().numpy()
        order = np.argsort(-scores)

        out: list[RetrievalHit] = []
        for rank, idx in enumerate(order, start=1):
            h = hits[int(idx)]
            out.append(
                replace(
                    h,
                    score=float(scores[int(idx)]),
                    rank=rank,
                )
            )
        if top_k is not None:
            out = out[: int(top_k)]
        return out


def projection_checkpoint_meta(
    head_type: ProjectionKind,
    *,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
    embedding_model_name: str,
) -> dict[str, Any]:
    """Build metadata dict stored next to weights."""

    return {
        "head_type": head_type,
        "input_dim": int(input_dim),
        "hidden_dim": int(hidden_dim),
        "output_dim": int(output_dim),
        "dropout": float(dropout),
        "embedding_model_name": embedding_model_name,
    }


def save_projection_checkpoint(
    path: str | Path,
    head: nn.Module,
    meta: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save projection ``state_dict`` and hyperparameters."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": head.state_dict(),
        "meta": {**meta, **(extra or {})},
    }
    torch.save(payload, path)


def load_projection_head_from_checkpoint(
    path: str | Path,
    *,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a projection head and its metadata from ``save_projection_checkpoint``."""

    path = Path(path)
    dev = device or torch.device("cpu")
    try:
        payload = torch.load(path, map_location=dev, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=dev)
    meta = dict(payload["meta"])
    head = build_projection_head(
        str(meta["head_type"]),
        int(meta["input_dim"]),
        hidden_dim=int(meta.get("hidden_dim", meta["input_dim"])),
        output_dim=int(meta["output_dim"]),
        dropout=float(meta.get("dropout", 0.0)),
    )
    head.load_state_dict(payload["model_state_dict"])
    head.to(dev)
    head.eval()
    return head, meta


def build_reranker_from_checkpoint(
    path: str | Path,
    *,
    device: torch.device | None = None,
) -> ProjectionReranker:
    """Convenience: load checkpoint and wrap as :class:`ProjectionReranker`."""

    head, _meta = load_projection_head_from_checkpoint(path, device=device)
    return ProjectionReranker(head, device=device or torch.device("cpu"))

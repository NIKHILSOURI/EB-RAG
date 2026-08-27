"""Diversity-aware final top-k selection for reranked candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from qrag.models.dense_retriever import RetrievalHit


@dataclass(frozen=True)
class DiversitySelectorConfig:
    enabled: bool = False
    method: str = "mmr"          # "mmr" (classical) or "quantum" (Gram-Schmidt interference)
    lambda_penalty: float = 0.15
    max_per_document: int = 1


def quantum_interference_select(
    hits: list[RetrievalHit],
    psi_docs: np.ndarray,
    *,
    top_k: int,
    max_per_document: int,
    lambda_penalty: float,
    chunk_to_doc_id: dict[str, str],
) -> list[RetrievalHit]:
    """Diversity via quantum destructive interference (Gram-Schmidt in ψ-space).

    Documents "interfere destructively" with already-selected ones, analogous to
    quantum destructive interference: a candidate document whose ψ state has
    large overlap with already-selected ψ states will have its orthogonal
    component (novelty) reduced toward zero and be deprioritized.

    Formally, let ψ₁, …, ψₛ be an orthonormal basis built incrementally from
    selected documents.  For candidate d, its *quantum novelty* is::

        novelty(d) = ‖ψ_d − Σᵢ ⟨ψᵢ|ψ_d⟩ψᵢ‖²  ∈ [0, 1]

    (the squared norm of the Gram-Schmidt residual).  Selection score::

        score(d) = (1 − λ) · normalized_reranker_score(d) + λ · novelty(d)

    Args:
        hits: Candidate hits from the reranker (same order as ``psi_docs`` rows).
        psi_docs: L2-normalized ψ state vectors ``[N, D]``, one row per hit.
        top_k: Number of documents to return.
        max_per_document: Max chunks from the same source document.
        lambda_penalty: Weight on quantum novelty vs reranker score.
            ``0`` = pure reranker order; ``1`` = purely novel documents first.
        chunk_to_doc_id: Maps ``chunk_id`` → source document id.

    Returns:
        Diverse top-k hits with updated ranks.
    """
    if not hits:
        return []
    k = min(int(top_k), len(hits))
    lam = float(lambda_penalty)
    max_doc = max(1, int(max_per_document))

    # Normalize reranker scores to [0, 1] for fair blending with novelty ∈ [0, 1]
    raw = np.array([float(h.score) for h in hits], dtype=np.float64)
    lo, hi = float(raw.min()), float(raw.max())
    denom = hi - lo
    norm_scores = np.ones(len(hits), dtype=np.float64) if denom < 1e-8 else (raw - lo) / denom

    # Gram-Schmidt orthonormal basis built from selected document ψ states
    selected_basis: list[np.ndarray] = []
    selected: list[RetrievalHit] = []
    per_doc: dict[str, int] = {}
    remaining = list(range(len(hits)))

    while remaining and len(selected) < k:
        best_combined = float("-inf")
        best_pos = -1

        for pos, idx in enumerate(remaining):
            h = hits[idx]
            doc_id = chunk_to_doc_id.get(h.chunk_id, h.chunk_id)
            if per_doc.get(doc_id, 0) >= max_doc:
                continue

            psi = psi_docs[idx].astype(np.float64)

            # Gram-Schmidt: project out selected-basis components
            psi_orth = psi.copy()
            for basis_vec in selected_basis:
                psi_orth = psi_orth - float(np.dot(psi_orth, basis_vec)) * basis_vec

            # Quantum novelty = squared norm of the orthogonal residual ∈ [0, 1]
            novelty = float(np.clip(np.dot(psi_orth, psi_orth), 0.0, 1.0))
            combined = (1.0 - lam) * float(norm_scores[idx]) + lam * novelty

            if combined > best_combined:
                best_combined = combined
                best_pos = pos

        if best_pos < 0:
            break

        chosen_idx = remaining.pop(best_pos)
        chosen = hits[chosen_idx]
        selected.append(chosen)

        # Extend Gram-Schmidt basis with the newly selected ψ
        psi_new = psi_docs[chosen_idx].astype(np.float64)
        for basis_vec in selected_basis:
            psi_new = psi_new - float(np.dot(psi_new, basis_vec)) * basis_vec
        n = float(np.sqrt(np.dot(psi_new, psi_new)))
        if n > 1e-8:
            selected_basis.append(psi_new / n)

        doc_id = chunk_to_doc_id.get(chosen.chunk_id, chosen.chunk_id)
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1

    return [replace(h, rank=r + 1) for r, h in enumerate(selected)]


def select_diverse_hits(
    hits: list[RetrievalHit],
    *,
    id_to_row: dict[str, int],
    chunk_vectors: np.ndarray,
    chunk_to_doc_id: dict[str, str],
    top_k: int,
    lambda_penalty: float,
    max_per_document: int,
) -> list[RetrievalHit]:
    """Greedy selection with redundancy penalty and per-document cap."""

    if not hits:
        return []
    k = min(int(top_k), len(hits))
    lam = float(lambda_penalty)
    max_doc = max(1, int(max_per_document))

    selected: list[RetrievalHit] = []
    selected_rows: list[int] = []
    per_doc_count: dict[str, int] = {}
    remaining = list(hits)

    while remaining and len(selected) < k:
        best_i = -1
        best_score = float("-inf")
        for i, h in enumerate(remaining):
            doc_id = chunk_to_doc_id.get(h.chunk_id, h.chunk_id)
            if per_doc_count.get(doc_id, 0) >= max_doc:
                continue
            base = float(h.score)
            pen = 0.0
            if selected_rows:
                row = id_to_row.get(h.chunk_id)
                if row is not None:
                    cur = chunk_vectors[int(row)]
                    sims = []
                    for sr in selected_rows:
                        ref = chunk_vectors[int(sr)]
                        denom = float(np.linalg.norm(cur) * np.linalg.norm(ref))
                        sims.append(0.0 if denom <= 0.0 else float(np.dot(cur, ref) / denom))
                    if sims:
                        pen = max(sims)
            adjusted = base - lam * pen
            if adjusted > best_score:
                best_score = adjusted
                best_i = i
        if best_i < 0:
            break
        chosen = remaining.pop(best_i)
        selected.append(chosen)
        row = id_to_row.get(chosen.chunk_id)
        if row is not None:
            selected_rows.append(int(row))
        doc_id = chunk_to_doc_id.get(chosen.chunk_id, chosen.chunk_id)
        per_doc_count[doc_id] = per_doc_count.get(doc_id, 0) + 1

    out: list[RetrievalHit] = []
    for rank, h in enumerate(selected, start=1):
        out.append(
            RetrievalHit(
                chunk_id=h.chunk_id,
                score=h.score,
                rank=rank,
                score_breakdown=h.score_breakdown,
            )
        )
    return out

"""Quantum-inspired reranking: density matrix states, Born-rule similarity, and
quantum interference diversity.

Architecture overview
---------------------
1. **PQC-MLP encoder** (optional) — maps frozen embeddings to a quantum feature
   space ``z = MLP(x)`` using a Parameterized Quantum Circuit-inspired architecture
   with orthogonal weight initialization and phase-gate modulation.

2. **Quantum state normalization** — ``ψ = z / ‖z‖``, mapping ``z`` to the unit
   sphere as a pure quantum state.

3. **Density matrix (mixed-state) query representation** — for query uncertainty,
   run ``K`` forward passes with MC dropout to obtain an ensemble
   ``{ψ_{q,k}}ₖ``.  The mixed-state density matrix is::

       ρ_q = (1/K) Σₖ ψ_{q,k} ψ_{q,k}ᵀ

   Similarity is the quantum fidelity (Born rule)::

       Tr(ρ_q ρ_d) = (1/K) Σₖ (ψ_{q,k} · ψ_d)²

4. **Entangled bridge state** (multi-hop) — for HotpotQA-style queries, after
   the first scoring pass the top bridge document is identified and an *entangled*
   query state is formed::

       ψ_entangled = normalize(ψ_q + α · ψ_bridge)

   This joint state scores candidates for the second supporting document,
   blending first-hop and second-hop relevance in a single quantum state.

5. **Quantum interference diversity** — Gram-Schmidt orthogonalization in ψ-space
   selects a diverse final context set.  Documents whose ψ state overlaps strongly
   with already-selected documents are destructively interfered away.

References
----------
* Born (1926) — Born rule: measurement probability ∝ |⟨ψ_q|ψ_d⟩|²
* Melucci (2015) — *A Basis for Information Retrieval in Context*
* Cerezo et al. (2021) — "Variational quantum algorithms", Nature Reviews Physics
* Nielsen & Chuang (2010) — *Quantum Computation and Quantum Information*, §2.4
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from qrag.models.classical_projection import load_projection_head_from_checkpoint
from qrag.models.dense_retriever import RetrievalHit
from qrag.models.diversity_selector import quantum_interference_select
from qrag.models.projection_heads import MLPProjection
from qrag.models.score_fusion import fuse_weighted_scores

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Core quantum state operations
# ---------------------------------------------------------------------------

def normalize_quantum_state(z: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Map raw features to unit-sphere quantum state ψ = z / (‖z‖ + ε).

    Args:
        z: ``[..., dim]`` — raw projected features.
        epsilon: Small constant for numerical stability.

    Returns:
        Same shape as ``z``, L2-normalized along the last dimension.
    """
    norm = z.norm(p=2, dim=-1, keepdim=True).clamp_min(0.0)
    return z / (norm + float(epsilon))


def quantum_similarity_scores(
    psi_query: torch.Tensor,
    psi_docs: torch.Tensor,
) -> torch.Tensor:
    """Born-rule fidelity S = (ψ_q · ψ_d)² for one query vs N documents.

    Args:
        psi_query: ``[dim]`` or ``[1, dim]`` — normalized query state.
        psi_docs: ``[N, dim]`` — normalized document states.

    Returns:
        Scores ``[N]``, non-negative (∈ [0, 1] for unit-norm inputs).
    """
    if psi_query.dim() == 1:
        psi_query = psi_query.unsqueeze(0)
    if psi_query.shape[0] != 1:
        raise ValueError("quantum_similarity_scores expects a single query row")
    dots = (psi_docs * psi_query).sum(dim=-1).clamp(-1e4, 1e4)
    return dots * dots


def cosine_similarity_scores(
    psi_query: torch.Tensor,
    psi_docs: torch.Tensor,
) -> torch.Tensor:
    """Linear dot-product similarity (ablation baseline using the same ψ states).

    Args:
        psi_query: ``[dim]`` or ``[1, dim]``.
        psi_docs: ``[N, dim]``.

    Returns:
        Scores ``[N]``.
    """
    if psi_query.dim() == 1:
        psi_query = psi_query.unsqueeze(0)
    if psi_query.shape[0] != 1:
        raise ValueError("cosine_similarity_scores expects a single query row")
    return (psi_docs * psi_query).sum(dim=-1).clamp(-1e4, 1e4)


# ---------------------------------------------------------------------------
# Enums and sub-modules
# ---------------------------------------------------------------------------

class QuantumSimilarityMode(str, Enum):
    """Second-stage scoring variant on normalized quantum states."""

    QUANTUM = "quantum"
    COSINE = "cosine"


class QuantumMLPProjection(nn.Module):
    """Explicit quantum MLP ``z = f(x)``; reuses :class:`MLPProjection`."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self._core = MLPProjection(input_dim, hidden_dim, output_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._core(x)


# ---------------------------------------------------------------------------
# QuantumReranker
# ---------------------------------------------------------------------------

class QuantumReranker:
    """Rerank dense FAISS shortlists with quantum-information-inspired scoring.

    Implements the full DM-RAG pipeline:

    1. PQC-MLP encoder (optional) → quantum state ψ
    2. Density matrix mixed-state query (``num_query_samples`` MC-dropout passes)
    3. Born-rule / overlap-blend scoring
    4. Entangled bridge state for multi-hop queries (``use_entangled_bridge``)
    5. Score fusion with dense retriever scores
    6. Quantum interference diversity (Gram-Schmidt, ``use_quantum_diversity``)
    """

    def __init__(
        self,
        *,
        mlp: nn.Module | None,
        epsilon: float,
        similarity: QuantumSimilarityMode | str = QuantumSimilarityMode.QUANTUM,
        use_projection: bool = True,
        fusion_enabled: bool = True,
        fusion_normalization: str = "minmax",
        dense_weight: float = 0.5,
        classical_weight: float = 0.0,
        quantum_weight: float = 0.5,
        score_variant: str = "overlap_blend",
        overlap_blend_alpha: float = 0.3,
        # Density matrix: mixed-state query
        num_query_samples: int = 1,
        # Entangled bridge for multi-hop
        use_entangled_bridge: bool = False,
        entangle_alpha: float = 0.4,
        entangle_blend: float = 0.35,
        num_bridge_docs: int = 1,
        # Quantum interference diversity
        use_quantum_diversity: bool = False,
        quantum_diversity_lambda: float = 0.1,
        quantum_diversity_max_per_doc: int = 1,
        device: torch.device | None = None,
    ) -> None:
        self._mlp = mlp
        self._epsilon = float(epsilon)
        self._similarity = (
            similarity
            if isinstance(similarity, QuantumSimilarityMode)
            else QuantumSimilarityMode(str(similarity).lower().strip())
        )
        self._use_projection = bool(use_projection)
        self._fusion_enabled = bool(fusion_enabled)
        self._fusion_normalization = str(fusion_normalization)
        self._dense_weight = float(dense_weight)
        self._classical_weight = float(classical_weight)
        self._quantum_weight = float(quantum_weight)
        self._score_variant = str(score_variant).lower().strip()
        self._overlap_blend_alpha = float(overlap_blend_alpha)
        # Density matrix
        self._num_query_samples = max(1, int(num_query_samples))
        # Entangled bridge
        self._use_entangled_bridge = bool(use_entangled_bridge)
        self._entangle_alpha = float(entangle_alpha)
        self._entangle_blend = float(entangle_blend)
        self._num_bridge_docs = max(1, int(num_bridge_docs))
        # Quantum interference diversity
        self._use_quantum_diversity = bool(use_quantum_diversity)
        self._quantum_diversity_lambda = float(quantum_diversity_lambda)
        self._quantum_diversity_max_per_doc = int(quantum_diversity_max_per_doc)
        self._device = device or torch.device("cpu")
        if self._mlp is not None:
            self._mlp.to(self._device)
            self._mlp.eval()

    @property
    def device(self) -> torch.device:
        return self._device

    def _to_t(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(self._device, dtype=torch.float32)
        return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self._device)

    @torch.inference_mode()
    def embed_to_z(self, embeddings: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Map frozen encoder embeddings to projected features z."""
        t = self._to_t(embeddings)
        if self._use_projection and self._mlp is not None:
            return self._mlp(t)
        return t

    @torch.inference_mode()
    def embed_to_psi(self, embeddings: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Map encoder embeddings to normalized quantum states ψ."""
        z = self.embed_to_z(embeddings)
        return normalize_quantum_state(z, self._epsilon)

    def embed_to_psi_ensemble(
        self,
        embeddings: np.ndarray | torch.Tensor,
        *,
        num_samples: int,
    ) -> torch.Tensor:
        """Density matrix representation: K normalized ψ states via MC dropout.

        Runs ``num_samples`` stochastic forward passes through the MLP with
        dropout *enabled* (train mode), generating an ensemble::

            {ψ_{q,k} = normalize(MLP_k(x))}_{k=1}^{K}

        The implicit mixed-state density matrix is::

            ρ_q = (1/K) Σₖ ψ_{q,k} ψ_{q,k}ᵀ

        For ``num_samples == 1`` or when no MLP is present, returns a single
        deterministic state (equivalent to a pure-state density matrix).

        Args:
            embeddings: ``[1, D]`` or ``[D]`` query embedding.
            num_samples: K — number of Monte Carlo dropout samples.

        Returns:
            Tensor ``[K, out_dim]`` of unit-norm ψ states.
        """
        t = self._to_t(embeddings)
        if t.dim() == 1:
            t = t.unsqueeze(0)  # [1, D]

        if self._mlp is None or num_samples <= 1:
            with torch.no_grad():
                psi = normalize_quantum_state(
                    self._mlp(t) if self._mlp is not None else t,
                    self._epsilon,
                )  # [1, out_dim]
            return psi.expand(max(1, num_samples), -1)  # [K, out_dim]

        # MC dropout: temporarily enable train mode to activate stochastic dropout
        self._mlp.train()
        try:
            samples = []
            for _ in range(num_samples):
                with torch.no_grad():
                    z_k = self._mlp(t)                          # [1, out_dim]
                    psi_k = normalize_quantum_state(z_k, self._epsilon)
                    samples.append(psi_k)
        finally:
            self._mlp.eval()

        return torch.cat(samples, dim=0)  # [K, out_dim]

    @torch.inference_mode()
    def score_candidates(
        self,
        query_embedding: np.ndarray | torch.Tensor,
        doc_embeddings: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Batched scores for one query vs all candidate rows.

        Uses the density matrix mixed-state formulation when
        ``num_query_samples > 1``:  ``Tr(ρ_q ρ_d) = (1/K) Σₖ (ψ_{q,k}·ψ_d)²``
        """
        q = self._to_t(
            query_embedding.reshape(1, -1)
            if isinstance(query_embedding, np.ndarray) and query_embedding.ndim == 1
            else query_embedding
        )
        if isinstance(q, torch.Tensor) and q.dim() == 1:
            q = q.unsqueeze(0)
        if q.shape[0] != 1:
            raise ValueError("score_candidates supports exactly one query")
        d = self._to_t(doc_embeddings)

        if self._num_query_samples > 1:
            psi_q_ens = self.embed_to_psi_ensemble(q, num_samples=self._num_query_samples)
            psi_d = self.embed_to_psi(d)
            dots = torch.mm(psi_q_ens, psi_d.T)  # [K, N]
            return dots.pow(2).mean(dim=0)        # (1/K) Σₖ (ψ_{q,k}·ψ_d)²

        psi_q = self.embed_to_psi(q)
        psi_d = self.embed_to_psi(d)
        if self._similarity == QuantumSimilarityMode.QUANTUM:
            return quantum_similarity_scores(psi_q.squeeze(0), psi_d)
        return cosine_similarity_scores(psi_q.squeeze(0), psi_d)

    @torch.inference_mode()
    def rerank_dense_hits(
        self,
        query_embedding: np.ndarray,
        hits: list[RetrievalHit],
        doc_embeddings: np.ndarray,
        *,
        top_k: int | None = None,
        chunk_to_doc_id: dict[str, str] | None = None,
    ) -> list[RetrievalHit]:
        """Rerank FAISS candidates with the full DM-RAG pipeline.

        Steps:
        1. Compute ψ states for all document candidates.
        2. Compute query density matrix (K MC-dropout samples → mixed state).
        3. Score via Born-rule / overlap-blend.
        4. Optionally create entangled bridge state (multi-hop) and blend scores.
        5. Fuse quantum scores with dense FAISS scores.
        6. Optionally apply quantum interference diversity (Gram-Schmidt).
        """
        if not hits:
            return []
        if doc_embeddings.shape[0] != len(hits):
            raise ValueError("doc_embeddings rows must match len(hits)")

        # --- 1. Document ψ states ----------------------------------------
        d = self._to_t(doc_embeddings)
        psi_d = self.embed_to_psi(d)                            # [N, out_dim]
        psi_d_np = psi_d.cpu().numpy().astype(np.float32)

        # --- 2. Query density matrix (mixed state) -----------------------
        q = self._to_t(query_embedding.reshape(1, -1))

        if self._num_query_samples > 1:
            psi_q_ens = self.embed_to_psi_ensemble(
                q, num_samples=self._num_query_samples
            )                                                    # [K, out_dim]
            # mean_dots: (1/K) Σₖ (ψ_{q,k}·ψ_d)  — linear overlap
            # mean_sq_dots: Tr(ρ_q ρ_d) = (1/K) Σₖ (ψ_{q,k}·ψ_d)²  — Born fidelity
            dots = torch.mm(psi_q_ens, psi_d.T)                 # [K, N]
            mean_dots = dots.mean(dim=0).cpu().numpy()           # [N]
            mean_sq_dots = dots.pow(2).mean(dim=0).cpu().numpy() # [N]
            # Mean query state (for entangled bridge)
            psi_q_mean = F.normalize(
                psi_q_ens.mean(dim=0, keepdim=True), p=2, dim=-1
            )                                                    # [1, out_dim]
        else:
            psi_q = self.embed_to_psi(q)                        # [1, out_dim]
            psi_q_mean = psi_q
            mean_dots = cosine_similarity_scores(
                psi_q.squeeze(0), psi_d
            ).cpu().numpy()                                      # [N]
            mean_sq_dots = np.square(mean_dots)                  # [N]

        # --- 3. Score variant ----------------------------------------
        if self._score_variant == "overlap_squared":
            quantum_scores = mean_sq_dots
        elif self._score_variant == "overlap_blend":
            a = float(np.clip(self._overlap_blend_alpha, 0.0, 1.0))
            quantum_scores = a * mean_dots + (1.0 - a) * mean_sq_dots
        elif self._score_variant == "bures":
            # Bures fidelity: F_B(ρ_q, ρ_d) = √Tr(ρ_q ρ_d) = √((1/K)Σₖ(ψ_{q,k}·ψ_d)²)
            # Amplifies separation between high- and low-similarity documents:
            # for scores near 1 (relevant), √x ≈ x; for scores near 0 (irrelevant), √x >> x.
            # Grounded in quantum information geometry (Uhlmann, 1976; Bures, 1969).
            quantum_scores = np.sqrt(np.clip(mean_sq_dots, 0.0, None))
        elif self._score_variant == "feature_head":
            quantum_scores = (
                0.15 * mean_dots
                + 0.35 * mean_sq_dots
                + 0.25 * np.abs(mean_dots)
                + 0.25 * np.array([float(h.score) for h in hits], dtype=np.float32)
            )
        else:
            raise ValueError(
                "quantum.score_variant must be one of: "
                "overlap_squared, overlap_blend, bures, feature_head"
            )

        # --- 4. Entangled bridge (multi-hop + quantum PRF) -----------
        if self._use_entangled_bridge and len(hits) > 1:
            # Multi-document bridge: average the top-K bridge document states.
            # K=1 → original single-bridge (HotpotQA first-hop).
            # K>1 → quantum pseudo-relevance feedback: the bridge state becomes
            #        a superposition of the K most relevant document states,
            #        analogous to Rocchio feedback in quantum state space.
            n_bridge = min(self._num_bridge_docs, len(hits))
            top_bridge_idx = np.argsort(-quantum_scores)[:n_bridge]
            psi_bridge_mean = psi_d[top_bridge_idx].mean(dim=0, keepdim=True)
            psi_bridge_mean = F.normalize(psi_bridge_mean, p=2, dim=-1)  # [1, D]

            # Entangled state: superposition of query and bridge centroid
            # ψ_ent = normalize(ψ_q + α · ψ_bridge_mean)
            psi_entangled = F.normalize(
                psi_q_mean + self._entangle_alpha * psi_bridge_mean,
                p=2, dim=-1,
            )                                                    # [1, out_dim]

            # Second-pass scores with entangled state
            entangled_dots = (psi_d * psi_entangled).sum(dim=-1).clamp(-1e4, 1e4)
            entangled_scores = entangled_dots.pow(2).cpu().numpy()

            # Blend: final = (1-β)·base + β·entangled
            β = float(np.clip(self._entangle_blend, 0.0, 1.0))
            quantum_scores = (1.0 - β) * quantum_scores + β * entangled_scores

        # --- 5. Score fusion -----------------------------------------
        classical_scores = mean_dots
        dense_scores = np.array([float(h.score) for h in hits], dtype=np.float32)

        if self._fusion_enabled:
            scores, _parts = fuse_weighted_scores(
                {
                    "dense": dense_scores,
                    "classical": classical_scores,
                    "quantum": quantum_scores,
                },
                {
                    "dense": self._dense_weight,
                    "classical": self._classical_weight,
                    "quantum": self._quantum_weight,
                },
                normalization=self._fusion_normalization,
            )
        else:
            scores = (
                quantum_scores
                if self._similarity == QuantumSimilarityMode.QUANTUM
                else classical_scores
            )

        # --- 6. Build reranked hit list --------------------------------
        order = np.argsort(-scores)
        out: list[RetrievalHit] = []
        for rank, idx in enumerate(order, start=1):
            h = hits[int(idx)]
            out.append(
                replace(
                    h,
                    score=float(scores[int(idx)]),
                    rank=rank,
                    score_breakdown={
                        "dense_score": float(dense_scores[int(idx)]),
                        "classical_score": float(classical_scores[int(idx)]),
                        "quantum_score": float(quantum_scores[int(idx)]),
                        "final_score": float(scores[int(idx)]),
                        "density_matrix_samples": self._num_query_samples,
                        "entangled_bridge": self._use_entangled_bridge,
                    },
                )
            )

        if top_k is not None:
            out = out[: int(top_k)]

        # --- 7. Quantum interference diversity (Gram-Schmidt) ---------
        if self._use_quantum_diversity and top_k is not None and len(out) > 1:
            # Reorder psi_d to match the reranked hit order for diversity selection
            hit_idx_map = {h.chunk_id: i for i, h in enumerate(hits)}
            psi_for_diversity = np.stack(
                [
                    psi_d_np[hit_idx_map[h.chunk_id]]
                    for h in out
                    if h.chunk_id in hit_idx_map
                ],
                axis=0,
            )  # [len(out), out_dim]
            cdmap = chunk_to_doc_id or {}
            out = quantum_interference_select(
                out,
                psi_for_diversity,
                top_k=int(top_k),
                max_per_document=self._quantum_diversity_max_per_doc,
                lambda_penalty=self._quantum_diversity_lambda,
                chunk_to_doc_id=cdmap,
            )

        return out


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def build_quantum_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    dropout: float,
) -> QuantumMLPProjection:
    """Construct a standard MLP quantum-state encoder ``z = f(x)``."""
    return QuantumMLPProjection(input_dim, hidden_dim, output_dim, dropout=dropout)


def load_quantum_mlp_from_checkpoint(
    path: str | Path,
    *,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict]:
    """Load MLP weights saved via classical projection training."""
    head, meta = load_projection_head_from_checkpoint(path, device=device)
    return head, meta


def build_quantum_reranker_from_config(
    *,
    input_dim: int,
    use_projection: bool,
    similarity: str,
    epsilon: float,
    hidden_dim: int,
    output_dim: int | None,
    dropout: float,
    checkpoint_path: Path | None,
    seed: int,
    fusion_enabled: bool = True,
    fusion_normalization: str = "minmax",
    dense_weight: float = 0.5,
    classical_weight: float = 0.0,
    quantum_weight: float = 0.5,
    score_variant: str = "overlap_blend",
    overlap_blend_alpha: float = 0.3,
    num_query_samples: int = 1,
    use_entangled_bridge: bool = False,
    entangle_alpha: float = 0.4,
    entangle_blend: float = 0.35,
    num_bridge_docs: int = 1,
    use_quantum_diversity: bool = False,
    quantum_diversity_lambda: float = 0.1,
    quantum_diversity_max_per_doc: int = 1,
    device: torch.device | None = None,
) -> QuantumReranker:
    """Factory: build QuantumReranker from config values.

    Loads MLP from checkpoint if available; falls back to Xavier-initialized
    random weights with a deterministic seed.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = str(similarity).lower().strip()
    if sim not in {"quantum", "cosine"}:
        raise ValueError("quantum.similarity must be 'quantum' or 'cosine'")

    mlp: nn.Module | None = None
    if use_projection:
        if checkpoint_path is not None and checkpoint_path.is_file():
            mlp, _meta = load_quantum_mlp_from_checkpoint(checkpoint_path, device=dev)
        else:
            warnings.warn(
                "Quantum reranking with use_projection=True but no checkpoint found; "
                "initializing MLP with Xavier and deterministic seed (not trained).",
                stacklevel=2,
            )
            torch.manual_seed(seed)
            out_d = int(output_dim) if output_dim is not None else int(input_dim)
            mlp = build_quantum_mlp(input_dim, int(hidden_dim), out_d, dropout=float(dropout))
            mlp.to(dev)

    return QuantumReranker(
        mlp=mlp,
        epsilon=epsilon,
        similarity=sim,
        use_projection=use_projection,
        fusion_enabled=fusion_enabled,
        fusion_normalization=fusion_normalization,
        dense_weight=dense_weight,
        classical_weight=classical_weight,
        quantum_weight=quantum_weight,
        score_variant=score_variant,
        overlap_blend_alpha=overlap_blend_alpha,
        num_query_samples=num_query_samples,
        use_entangled_bridge=use_entangled_bridge,
        entangle_alpha=entangle_alpha,
        entangle_blend=entangle_blend,
        num_bridge_docs=num_bridge_docs,
        use_quantum_diversity=use_quantum_diversity,
        quantum_diversity_lambda=quantum_diversity_lambda,
        quantum_diversity_max_per_doc=quantum_diversity_max_per_doc,
        device=dev,
    )

"""Learned linear / MLP projections on frozen encoder embeddings."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


class LinearProjection(nn.Module):
    """Single linear map ``input_dim`` → ``output_dim`` (no activation)."""

    def __init__(self, input_dim: int, output_dim: int, *, bias: bool = True) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.proj = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Tensor of shape ``(..., input_dim)``.

        Returns:
            Projected tensor of shape ``(..., output_dim)``.
        """

        return self.proj(x)


class MLPProjection(nn.Module):
    """Two-layer MLP: ``input_dim`` → ``hidden_dim`` → ``output_dim`` with GELU and dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        d = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(d),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Tensor of shape ``(..., input_dim)``.

        Returns:
            Projected tensor of shape ``(..., output_dim)``.
        """

        return self.net(x)


class MLPProjectionLayerNorm(nn.Module):
    """Two-layer MLP with optional LayerNorm on output."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.0,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        d = float(dropout)
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(hidden_dim, output_dim),
        ]
        if use_layernorm:
            layers.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PQCMLPProjection(nn.Module):
    """Parameterized Quantum Circuit (PQC)-inspired MLP for quantum state encoding.

    Architecture mirrors a 3-gate PQC layer::

        x → [Ry rotation] → [Phase gate] → [CNOT entanglement] → [Rz rotation] → z

    Key properties aligned with quantum gate operations:

    * **Rotation layers (Ry/Rz analog)**: Linear maps with *orthogonal* initialization,
      so the initial transformation is a proper rotation (unitary analog).
    * **Phase gate**: Learned per-dimension ``cos(θ)`` modulation ∈ [-1, 1].
      Models quantum phase-kickback / constructive and destructive interference
      between feature dimensions.
    * **Entanglement layer (CNOT network analog)**: Full-rank linear mixing that
      creates correlations across all hidden dimensions, analogous to a ladder of
      CNOT gates creating entanglement between qubits.
    * **LayerNorm between gates**: Enforces amplitude normalization, keeping
      activations on the unit sphere — consistent with quantum state normalization.

    After projection, calling :func:`normalize_quantum_state` on the output maps
    ``z`` to a valid unit-sphere pure quantum state ``ψ = z / ‖z‖``.

    References:
        Cerezo et al., "Variational quantum algorithms", *Nature Reviews Physics*,
        2021. Architecture adapted for classical simulation of a PQC.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Gate 1 — Ry-analog: rotates input into hidden space
        self.rot1 = nn.Linear(input_dim, hidden_dim, bias=True)
        # Phase gate — learned amplitude modulation ∈ [-1, 1] per dimension
        self.phase = nn.Parameter(torch.zeros(hidden_dim))
        # Gate 2 — CNOT-analog: full-rank entanglement in hidden space
        self.entangle = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # Gate 3 — Rz-analog: rotates to output space
        self.rot2 = nn.Linear(hidden_dim, output_dim, bias=True)

        # Amplitude normalization between gates (state-normalization analog)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(float(dropout))

        # Orthogonal initialization: rotation layers start as proper unitary maps
        nn.init.orthogonal_(self.rot1.weight)
        nn.init.orthogonal_(self.rot2.weight)
        nn.init.orthogonal_(self.entangle.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map input embeddings to quantum-circuit-inspired feature space.

        Args:
            x: ``[..., input_dim]``.

        Returns:
            Projected tensor ``[..., output_dim]``.
        """
        # Gate 1: Ry rotation
        z = self.rot1(x)
        z = self.norm1(z)
        # Phase gate: cos(θ) ∈ [-1, 1] — signed amplitude modulation
        # Negative phase creates destructive interference (dim-wise amplitude flip)
        z = z * torch.cos(self.phase)
        z = F.gelu(z)
        z = self.drop(z)
        # Gate 2: CNOT-style entanglement (generates inter-dimension correlations)
        z = self.entangle(z)
        z = self.norm2(z)
        z = F.gelu(z)
        z = self.drop(z)
        # Gate 3: Rz rotation to output dimension
        z = self.rot2(z)
        return z


ProjectionKind = Literal["linear", "mlp", "mlp_ln", "pqc_mlp"]


def build_projection_head(
    kind: ProjectionKind,
    input_dim: int,
    *,
    hidden_dim: int,
    output_dim: int,
    dropout: float = 0.0,
) -> nn.Module:
    """Factory for projection modules used in Q-RAG reranking.

    Args:
        kind: ``linear`` or ``mlp``.
        input_dim: Encoder embedding size.
        hidden_dim: MLP hidden width (ignored for linear heads).
        output_dim: Projected dimension (cosine space).
        dropout: Dropout probability on the MLP hidden layer.

    Returns:
        A ``torch.nn.Module`` mapping ``[*, input_dim]`` → ``[*, output_dim]``.
    """

    k = str(kind).lower().strip()
    if k == "linear":
        return LinearProjection(input_dim, output_dim)
    if k == "mlp":
        return MLPProjection(input_dim, hidden_dim, output_dim, dropout=dropout)
    if k == "mlp_ln":
        return MLPProjectionLayerNorm(input_dim, hidden_dim, output_dim, dropout=dropout, use_layernorm=True)
    if k == "pqc_mlp":
        return PQCMLPProjection(input_dim, hidden_dim, output_dim, dropout=dropout)
    raise ValueError(f"Unknown projection head kind: {kind!r}")

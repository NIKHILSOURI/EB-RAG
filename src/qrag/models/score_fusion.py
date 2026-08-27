"""Score normalization and fusion utilities for second-stage reranking."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np


def normalize_scores(scores: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Normalize score vectors into a stable comparable range."""

    x = np.asarray(scores, dtype=np.float32)
    if x.size == 0:
        return x
    m = str(method).lower().strip()
    if m in {"none", "identity"}:
        return x
    if m == "minmax":
        lo = float(np.min(x))
        hi = float(np.max(x))
        denom = hi - lo
        if math.isclose(denom, 0.0):
            return np.zeros_like(x, dtype=np.float32)
        return (x - lo) / denom
    if m == "zscore":
        mu = float(np.mean(x))
        sd = float(np.std(x))
        if math.isclose(sd, 0.0):
            return np.zeros_like(x, dtype=np.float32)
        return (x - mu) / sd
    raise ValueError(f"Unknown normalization method: {method!r}")


def fuse_weighted_scores(
    score_map: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    *,
    normalization: str = "minmax",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fuse named score arrays by weighted sum after optional normalization."""

    keys = [k for k in score_map.keys() if k in weights and float(weights[k]) != 0.0]
    if not keys:
        raise ValueError("No active score keys for fusion")
    prepared: dict[str, np.ndarray] = {}
    total = 0.0
    for k in keys:
        s = normalize_scores(np.asarray(score_map[k], dtype=np.float32), method=normalization)
        prepared[k] = s
        total += float(weights[k])
    if total <= 0.0:
        raise ValueError("Sum of active fusion weights must be positive")
    fused = np.zeros_like(prepared[keys[0]], dtype=np.float32)
    for k in keys:
        fused = fused + prepared[k] * (float(weights[k]) / total)
    return fused, prepared

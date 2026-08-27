"""Simple statistics utilities for multi-run reporting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def mean_std_ci(values: list[float], ci_z: float = 1.96) -> dict[str, float] | None:
    """Return mean/std/95% CI summary for a list of values."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else 0.0
    ci = ci_z * se
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "ci95_low": mean - ci,
        "ci95_high": mean + ci,
        "se": se,
    }


def format_mean_std_ci(values: list[float], decimals: int = 4) -> str | None:
    """Format mean +- std with CI for markdown-friendly tables."""
    s = mean_std_ci(values)
    if s is None:
        return None
    m = f"{s['mean']:.{decimals}f}"
    st = f"{s['std']:.{decimals}f}"
    lo = f"{s['ci95_low']:.{decimals}f}"
    hi = f"{s['ci95_high']:.{decimals}f}"
    return f"{m} +/- {st} [{lo}, {hi}]"


def paired_permutation_pvalue(
    a: list[float],
    b: list[float],
    *,
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict[str, float] | None:
    """Two-sided paired permutation test for mean difference (a - b)."""
    if not a or not b:
        return None
    n = min(len(a), len(b))
    if n == 0:
        return None
    aa = np.asarray(a[:n], dtype=np.float64)
    bb = np.asarray(b[:n], dtype=np.float64)
    diff = aa - bb
    observed = float(diff.mean())
    if np.allclose(diff, 0.0):
        return {"n": float(n), "delta_mean": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_permutations, n))
    perm_means = (signs * diff).mean(axis=1)
    p = float((np.abs(perm_means) >= abs(observed)).mean())
    return {"n": float(n), "delta_mean": observed, "p_value": p}


def aligned_values_from_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    key: str,
) -> tuple[list[float], list[float]]:
    """Align per-query metric values by query_id from two result sets."""
    by_id_a = {str(r.get("query_id")): r for r in rows_a if r.get("query_id") is not None}
    by_id_b = {str(r.get("query_id")): r for r in rows_b if r.get("query_id") is not None}
    common = sorted(set(by_id_a.keys()) & set(by_id_b.keys()))
    out_a: list[float] = []
    out_b: list[float] = []
    for qid in common:
        va = by_id_a[qid].get(key)
        vb = by_id_b[qid].get(key)
        if isinstance(va, bool):
            va = 1.0 if va else 0.0
        if isinstance(vb, bool):
            vb = 1.0 if vb else 0.0
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out_a.append(float(va))
            out_b.append(float(vb))
    return out_a, out_b

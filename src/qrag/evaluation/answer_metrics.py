"""Answer-level metrics (Exact Match, F1) — thin layer over generation_metrics."""

from __future__ import annotations

from qrag.evaluation.generation_metrics import (
    best_em_f1_over_references,
    exact_match,
    f1_score,
    normalize_answer,
)

__all__ = [
    "best_em_f1_over_references",
    "exact_match",
    "f1_score",
    "normalize_answer",
]

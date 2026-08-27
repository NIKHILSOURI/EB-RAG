"""Answer-level Exact Match and token F1 (SQuAD-style normalization)."""

from __future__ import annotations

import re
import string


def _normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation (except words), collapse whitespace."""

    t = text.lower()
    t = t.translate(str.maketrans("", "", string.punctuation))
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_answer(text: str) -> str:
    """Public alias for EM/F1-style normalization (also used by faithfulness)."""

    return _normalize_answer(text)


def exact_match(prediction: str, ground_truth: str) -> bool:
    """1 if normalized strings match exactly."""

    return _normalize_answer(prediction) == _normalize_answer(ground_truth)


def _f1_tokens(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = 0
    ref_counts: dict[str, int] = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    for t in pred_tokens:
        if ref_counts.get(t, 0) > 0:
            common += 1
            ref_counts[t] -= 1
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 after whitespace tokenization on normalized text."""

    p = _normalize_answer(prediction).split()
    g = _normalize_answer(ground_truth).split()
    return _f1_tokens(p, g)


def best_em_f1_over_references(prediction: str, references: list[str]) -> tuple[bool, float]:
    """Max EM and max F1 across multiple acceptable reference strings."""

    if not references:
        return False, 0.0
    em_any = False
    f1_best = 0.0
    for ref in references:
        if not ref:
            continue
        em_any = em_any or exact_match(prediction, ref)
        f1_best = max(f1_best, f1_score(prediction, ref))
    return em_any, f1_best

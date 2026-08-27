"""Answer faithfulness against retrieved context (deterministic + optional LLM hook)."""

from __future__ import annotations

from enum import Enum

from qrag.evaluation.generation_metrics import normalize_answer


class FaithfulnessMode(str, Enum):
    """How to score faithfulness."""

    LEXICAL = "lexical"
    LLM_JUDGE = "llm_judge"


def faithfulness_token_overlap(answer: str, contexts: list[str]) -> float:
    """Share of normalized answer tokens that appear in the concatenated context.

    This is a **deterministic** proxy for whether the generated answer is grounded
    in the retrieved passages (token coverage in ``[0, 1]``). It does not use an
    LLM or NLI model.

    Args:
        answer: Model answer string.
        contexts: Text of each retrieved chunk, in rank order.

    Returns:
        ``1.0`` for empty/whitespace answers; otherwise
        ``(# answer tokens found in context) / (# answer tokens)``.
    """

    if not (answer or "").strip():
        return 1.0
    joint = " ".join(contexts)
    a_norm = normalize_answer(answer)
    c_norm = normalize_answer(joint)
    toks = [t for t in a_norm.split() if t]
    if not toks:
        return 1.0
    cset = set(c_norm.split())
    hit = sum(1 for t in toks if t in cset)
    return hit / len(toks)


def compute_faithfulness(
    answer: str,
    contexts: list[str],
    mode: str | FaithfulnessMode = FaithfulnessMode.LEXICAL,
    *,
    llm_judge_fn: object | None = None,
) -> tuple[float | None, str]:
    """Compute faithfulness score and a short method tag.

    Args:
        answer: Generated answer.
        contexts: Retrieved passage texts.
        mode: ``lexical`` (default) or ``llm_judge`` (requires ``llm_judge_fn``).
        llm_judge_fn: Callable ``(answer, contexts) -> float in [0,1]`` if used.

    Returns:
        ``(score, method_description)``. LLM mode returns ``(None, reason)`` if
        no judge is configured (disabled by default).
    """

    m = FaithfulnessMode(mode) if isinstance(mode, str) else mode
    if m == FaithfulnessMode.LEXICAL:
        return faithfulness_token_overlap(answer, contexts), "lexical_token_overlap"
    if m == FaithfulnessMode.LLM_JUDGE:
        if llm_judge_fn is None:
            return None, "llm_judge_disabled"
        try:
            score = float(llm_judge_fn(answer, contexts))  # type: ignore[operator]
            return max(0.0, min(1.0, score)), "llm_judge"
        except Exception:
            return None, "llm_judge_error"
    return faithfulness_token_overlap(answer, contexts), "lexical_token_overlap"

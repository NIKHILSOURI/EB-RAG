"""Lexical rerankers over dense candidate pools."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace

from qrag.models.dense_retriever import RetrievalHit

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> list[str]:
    return TOKEN_RE.findall((s or "").lower())


class BM25CandidateReranker:
    """Approximate BM25 on dense shortlist candidates."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, hybrid_alpha: float | None = None) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.hybrid_alpha = hybrid_alpha

    def rerank_dense_hits_text(
        self,
        query_text: str,
        hits: list[RetrievalHit],
        candidate_texts: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        if not hits:
            return []
        if len(candidate_texts) != len(hits):
            raise ValueError("candidate_texts length must match hits length")
        q_toks = _tok(query_text)
        if not q_toks:
            return hits[: int(top_k)] if top_k is not None else list(hits)

        docs = [_tok(t) for t in candidate_texts]
        n_docs = len(docs)
        avgdl = sum(len(d) for d in docs) / max(1, n_docs)
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))

        scores: list[float] = []
        for i, d in enumerate(docs):
            tf = Counter(d)
            dl = max(1, len(d))
            score = 0.0
            for t in q_toks:
                n_q = df.get(t, 0)
                if n_q == 0:
                    continue
                idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
                f = tf.get(t, 0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1e-12)))
                if denom > 0:
                    score += idf * ((f * (self.k1 + 1.0)) / denom)
            if self.hybrid_alpha is not None:
                dense = float(hits[i].score)
                score = float(self.hybrid_alpha) * dense + (1.0 - float(self.hybrid_alpha)) * score
            scores.append(float(score))

        order = sorted(range(len(hits)), key=lambda x: scores[x], reverse=True)
        out = [replace(hits[idx], score=float(scores[idx]), rank=rank + 1) for rank, idx in enumerate(order)]
        if top_k is not None:
            out = out[: int(top_k)]
        return out

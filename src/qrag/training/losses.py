"""Loss functions for projection-based retrieval."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def triplet_margin_cosine_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    *,
    margin: float = 0.2,
) -> torch.Tensor:
    """Triplet loss in cosine space after row L2 normalization.

    Args:
        query: ``[B, D]`` projected queries (not necessarily normalized).
        positive: ``[B, D]`` projected positives.
        negatives: ``[B, N, D]`` projected negatives per query.
        margin: Desired gap between positive and hardest negative cosine.

    Returns:
        Scalar loss averaged over the batch.
    """

    q = F.normalize(query, p=2, dim=-1)
    p = F.normalize(positive, p=2, dim=-1)
    n = F.normalize(negatives, p=2, dim=-1)

    sim_pos = (q * p).sum(dim=-1)  # [B]
    sim_neg = (n * q.unsqueeze(1)).sum(dim=-1)  # [B, N]
    hardest = sim_neg.max(dim=1).values
    loss = F.relu(margin - sim_pos + hardest)
    return loss.mean()


def contrastive_infonce_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE / multi-class softmax over ``{positive, negatives}``.

    Args:
        query: ``[B, D]``.
        positive: ``[B, D]``.
        negatives: ``[B, N, D]``.
        temperature: Temperature on logits.

    Returns:
        Scalar cross-entropy loss averaged over queries in the batch.
    """

    q = F.normalize(query, p=2, dim=-1)
    p = F.normalize(positive, p=2, dim=-1)
    n = F.normalize(negatives, p=2, dim=-1)

    pos_logit = (q * p).sum(dim=-1, keepdim=True) / temperature  # [B,1]
    neg_logits = (n * q.unsqueeze(1)).sum(dim=-1) / temperature  # [B,N]
    logits = torch.cat([pos_logit, neg_logits], dim=1)  # [B, 1+N]
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)


def born_rule_infonce_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE using squared dot product (Born-rule) as similarity.

    Aligns training with quantum inference scoring ``s = (psi_q · psi_d)^2``.
    Positive pairs are encouraged to have dot product → 1; negatives → 0.
    Negatives with large |dot| (both +1 and -1 directions) are penalized,
    which teaches the MLP to project negatives orthogonal to the query state.

    Args:
        query: ``[B, D]``.
        positive: ``[B, D]``.
        negatives: ``[B, N, D]``.
        temperature: Temperature on logits (applied after squaring).

    Returns:
        Scalar cross-entropy loss averaged over queries in the batch.
    """

    q = F.normalize(query, p=2, dim=-1)
    p = F.normalize(positive, p=2, dim=-1)
    n = F.normalize(negatives, p=2, dim=-1)

    pos_dot = (q * p).sum(dim=-1, keepdim=True)          # [B, 1]
    neg_dots = (n * q.unsqueeze(1)).sum(dim=-1)            # [B, N]

    # Born-rule: square the overlaps before softmax
    pos_logit = pos_dot.pow(2) / temperature               # [B, 1]
    neg_logits = neg_dots.pow(2) / temperature             # [B, N]

    logits = torch.cat([pos_logit, neg_logits], dim=1)     # [B, 1+N]
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)

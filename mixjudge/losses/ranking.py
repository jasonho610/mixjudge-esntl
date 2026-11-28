"""Severity ranking: the loss that teaches how much of an issue is present.

Paper, Section 3.1, Equation 4:

    As for severity-order supervision, the ranking loss L_rank uses every
    ordered pair in a severity group, including clean-to-degraded comparisons:

        L_rank = softplus[ -{ s(A_i^{s2}, q_i) - s(A_i^{s1}, q_i) } ],  s2 > s1

"Including clean-to-degraded comparisons" is why `clean` carries severity rank
0 rather than sitting outside the ordering: the clean state is the bottom rung
of every ladder, and comparing each rung against it is what anchors the scale.

All scores come from the issue's **anchor**, not from the batch's sampled
captions. The anchor is degree-neutral, so the only thing that varies across a
severity group is the audio.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ranking_terms(scores: torch.Tensor,
                  ranks: list[int]) -> list[tuple[int, int, torch.Tensor]]:
    """Every ordered pair's unnormalized penalty.

    This is Equation 4 as printed: one `softplus` per ordered pair, with no
    normalization. Returned as `(stronger, weaker, penalty)` so a caller can
    see which constraint contributed what.

    Args:
        scores: `(n,)` anchor similarities for one severity group, in group
            order.
        ranks: `(n,)` severity ranks, same order. Clean is 0.
    """
    _validate(scores, ranks)
    terms = []
    for i in range(len(ranks)):
        for j in range(len(ranks)):
            if ranks[i] > ranks[j]:
                terms.append((i, j, F.softplus(-(scores[i] - scores[j]))))
    return terms


def ranking_loss(scores: torch.Tensor, ranks: list[int],
                 normalize: bool = True) -> torch.Tensor:
    """The severity-ranking loss for one severity group.

    Args:
        scores: `(n,)` anchor similarities, in group order.
        ranks: `(n,)` severity ranks, same order.
        normalize: divide by `n²`, as the submitted implementation does. See
            `mixjudge.losses.objective` for why this is the default and what it
            means for the printed equation.

    Returns:
        A scalar: the sum over ordered pairs, divided by `n²` when normalizing.
        A group with no ordered pair — a single state — contributes exactly
        zero rather than raising.
    """
    terms = ranking_terms(scores, ranks)
    if not terms:
        return scores.new_zeros(())
    total = torch.stack([penalty for _, _, penalty in terms]).sum()
    if normalize:
        total = total / len(ranks) ** 2
    return total


def n_ranking_pairs(ranks: list[int]) -> int:
    """How many ordered pairs a severity group contributes."""
    return sum(1 for i in range(len(ranks)) for j in range(len(ranks))
               if ranks[i] > ranks[j])


def _validate(scores: torch.Tensor, ranks: list[int]) -> None:
    if scores.ndim != 1:
        raise ValueError(
            f"expected a 1-D score vector for one severity group, got "
            f"{tuple(scores.shape)}. Index the anchor panel first: "
            f"scores[:, anchor_index[issue]]")
    if len(ranks) != scores.shape[0]:
        raise ValueError(
            f"got {scores.shape[0]} scores but {len(ranks)} ranks; they must "
            f"describe the same group members in the same order")
    if scores.shape[0] == 0:
        raise ValueError("cannot rank an empty severity group")


__all__ = ["ranking_terms", "ranking_loss", "n_ranking_pairs"]

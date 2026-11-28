"""Issue selectivity: the loss that teaches which issue is present.

Paper, Section 3.1, Equation 2:

    For the issue-selectivity loss, define the clean-relative score change
    Δ_j = s(A_i^s, q_j) - s(A^0, q_j), then

        L_sel = ReLU[ 0.05 - Δ_i + max_{j != i} Δ_j ]

Read in words: when a state carries issue `i`, the score for issue `i` should
rise *more* than the score for any other issue, by at least a margin. That is a
stronger demand than "the right issue scores highest" — it is about which score
*moved*, relative to the same clip's clean state, which is what makes the
comparison fair across clips with different baselines.

Scores come from the fixed issue anchors. Batch-sampled captions vary and
cannot be relied on to cover every issue in a given batch, so the anchors
provide a stable comparison axis.

This is the loss the paper credits, together with the opposite-issue loss, with
sharply improving every critic-exam metric: selectivity `S_sel` goes from .384
to .838 when the two are added.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

#: The margin by which the present issue's rise must exceed every other's.
SELECTIVITY_MARGIN = 0.05


def selectivity_term(
    degraded_scores: torch.Tensor,
    clean_scores: torch.Tensor,
    issue_index: int,
    margin: float = SELECTIVITY_MARGIN,
) -> torch.Tensor:
    """The unnormalized penalty for one degraded state.

    Equation 2 as printed, for a single state.

    Args:
        degraded_scores: `(n_issues,)` anchor similarities for the degraded
            state.
        clean_scores: `(n_issues,)` anchor similarities for the *same clip's*
            clean state. Same clip is the point: the subtraction is what
            removes the clip's own baseline.
        issue_index: which anchor is the injected issue.
        margin: 0.05 in the submitted objective.

    Returns:
        A scalar, zero when the constraint is already satisfied.
    """
    _validate(degraded_scores, clean_scores, issue_index)
    deltas = degraded_scores - clean_scores
    target_delta = deltas[issue_index]
    others = torch.cat([deltas[:issue_index], deltas[issue_index + 1:]])
    return F.relu(margin - target_delta + others.max())


def selectivity_loss(
    scores: torch.Tensor,
    issue_indices: list[int | None],
    clean_position: int = 0,
    margin: float = SELECTIVITY_MARGIN,
    normalize: bool = True,
) -> torch.Tensor:
    """The selectivity loss for one comparison group.

    Args:
        scores: `(n, n_issues)` anchor similarities for the group's members, in
            group order.
        issue_indices: one per member. `None` for a member carrying no injected
            issue — the clean state, and any state whose issue is unknown —
            which contributes nothing. Only the clean state at
            `clean_position` is used as the reference.
        clean_position: which member is the clean state. First, by convention.
        margin: 0.05 in the submitted objective.
        normalize: divide by the group size, as the submitted implementation
            does.

    Returns:
        A scalar: the sum over the group's degraded members.
    """
    if scores.ndim != 2:
        raise ValueError(
            f"expected (n_members, n_issues) scores, got {tuple(scores.shape)}")
    if len(issue_indices) != scores.shape[0]:
        raise ValueError(
            f"got {scores.shape[0]} members but {len(issue_indices)} issue "
            f"indices")
    if not 0 <= clean_position < scores.shape[0]:
        raise ValueError(
            f"clean_position {clean_position} is outside a group of "
            f"{scores.shape[0]}")

    clean_scores = scores[clean_position]
    total = scores.new_zeros(())
    for position, issue_index in enumerate(issue_indices):
        if position == clean_position or issue_index is None:
            continue
        total = total + selectivity_term(scores[position], clean_scores,
                                         issue_index, margin)
    if normalize:
        total = total / scores.shape[0]
    return total


def _validate(degraded: torch.Tensor, clean: torch.Tensor,
              issue_index: int) -> None:
    if degraded.ndim != 1 or clean.ndim != 1:
        raise ValueError(
            f"expected 1-D score vectors over the anchor panel, got "
            f"{tuple(degraded.shape)} and {tuple(clean.shape)}")
    if degraded.shape != clean.shape:
        raise ValueError(
            f"degraded {tuple(degraded.shape)} and clean {tuple(clean.shape)} "
            f"must score the same anchor panel")
    if degraded.shape[0] < 2:
        raise ValueError(
            "selectivity needs at least two issues to compare between")
    if not 0 <= issue_index < degraded.shape[0]:
        raise ValueError(
            f"issue_index {issue_index} is outside a panel of "
            f"{degraded.shape[0]} issues")


__all__ = ["SELECTIVITY_MARGIN", "selectivity_term", "selectivity_loss"]

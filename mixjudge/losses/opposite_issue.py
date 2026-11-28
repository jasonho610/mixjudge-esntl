"""Opposite-issue discrimination: the loss that teaches which way a fault points.

Paper, Section 3.1, Equation 3:

    For the opposite-issue loss, let q_ī name the opposite of issue i:

        L_opp = ReLU[ 0.10 - s(A_i^s, q_i) + s(A_i^s, q_ī) ]

    Masking is omitted from this loss due to its lack of the opposite label.

This is the loss that separates *too loud* from *too quiet*. Both describe a
level problem, both are phrased almost identically, and a model that has merely
learned "something is wrong with the level" scores them alike. The margin
demands the correct pole outscore its opposite by at least 0.10.

Unlike selectivity, this is not clean-relative: it compares two scores on the
*same* state, so the clip's own baseline cancels without needing a subtraction.

**`masking` is skipped, and that is correct rather than missing.** It is a
one-sided relational problem with no named opposite in text vocabulary, so the
paper declines to force a twelfth symmetric label. A caller passing `masking`
gets zero, not an error — see `opposite_issue_term`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mixjudge.curriculum import issues as iss

#: The margin by which the correct pole must outscore its opposite.
OPPOSITE_MARGIN = 0.10


def opposite_issue_term(
    scores: torch.Tensor,
    issue_index: int,
    opposite_index: int | None,
    margin: float = OPPOSITE_MARGIN,
) -> torch.Tensor:
    """The unnormalized penalty for one degraded state.

    Equation 3 as printed, for a single state.

    Args:
        scores: `(n_issues,)` anchor similarities for the degraded state.
        issue_index: which anchor is the injected issue.
        opposite_index: the opposing pole's anchor, or `None` for an issue with
            no named opposite. `None` yields exactly zero — the state is
            excluded from this supervision, not penalized by it.
        margin: 0.10 in the submitted objective.
    """
    if scores.ndim != 1:
        raise ValueError(
            f"expected a 1-D score vector over the anchor panel, got "
            f"{tuple(scores.shape)}")
    if not 0 <= issue_index < scores.shape[0]:
        raise ValueError(
            f"issue_index {issue_index} is outside a panel of "
            f"{scores.shape[0]} issues")
    if opposite_index is None:
        return scores.new_zeros(())
    if not 0 <= opposite_index < scores.shape[0]:
        raise ValueError(
            f"opposite_index {opposite_index} is outside a panel of "
            f"{scores.shape[0]} issues")
    if opposite_index == issue_index:
        raise ValueError(
            f"an issue cannot be its own opposite (index {issue_index})")
    return F.relu(margin - scores[issue_index] + scores[opposite_index])


def opposite_issue_loss(
    scores: torch.Tensor,
    issues: list[str | None],
    clean_position: int = 0,
    margin: float = OPPOSITE_MARGIN,
    normalize: bool = True,
    panel: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """The opposite-issue loss for one comparison group.

    Args:
        scores: `(n, n_issues)` anchor similarities, in group order.
        issues: one issue name per member, `None` for the clean state or a
            member with no injected issue.
        clean_position: which member is the clean state.
        margin: 0.10 in the submitted objective.
        normalize: divide by the group size, as the submitted implementation
            does.
        panel: the anchor panel's issue order. Defaults to the curriculum's.

    Returns:
        A scalar. Members whose issue has no named opposite — `masking` —
        contribute nothing.
    """
    if scores.ndim != 2:
        raise ValueError(
            f"expected (n_members, n_issues) scores, got {tuple(scores.shape)}")
    if len(issues) != scores.shape[0]:
        raise ValueError(
            f"got {scores.shape[0]} members but {len(issues)} issue names")

    panel = panel or iss.issues()
    index = {name: i for i, name in enumerate(panel)}

    total = scores.new_zeros(())
    for position, issue in enumerate(issues):
        if position == clean_position or issue is None:
            continue
        opposite = iss.opposite_of(issue)
        total = total + opposite_issue_term(
            scores[position], index[issue],
            None if opposite is None else index[opposite], margin)
    if normalize:
        total = total / scores.shape[0]
    return total


def supervised_issues(panel: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """The issues this loss can supervise — the ten that form opposite pairs."""
    panel = panel or iss.issues()
    return tuple(i for i in panel if iss.opposite_of(i) is not None)


__all__ = ["OPPOSITE_MARGIN", "opposite_issue_term", "opposite_issue_loss",
           "supervised_issues"]

"""The full objective: state matching plus three auxiliary terms.

Paper, Section 3.1, Equation 5:

    L = L_sig + .3 L_rank + .1 L_sel + .1 L_opp

    where the margins and weights were set heuristically.

Each term teaches something the others do not, and the paper's Table 2 ablation
shows they are complementary rather than cumulative — adding `L_rank` improves
severity ordering substantially while leaving issue selectivity poor and *worse*
on menu selection, and the two margin losses then sharply improve every
critic-exam metric while recovering strong menu correlation.

---

## Normalization: the one place the code and the printed equations differ

Equations 2, 3, and 4 are written per constraint, with no normalization. The
implementation that trained the released checkpoint accumulates them **per
group**: the ranking term is divided by the squared group size, the selectivity
and opposite-issue terms by the group size, and the results are summed across
the batch's groups.

So a faithful reference implementation has to choose. This module reproduces
the **source arithmetic**, because that is what the released weights were
trained with and what every published number reflects. The unnormalized
per-constraint form is available on every term through `normalize=False`, for a
reader checking the equations as printed.

The practical consequence is that a group's contribution does not grow with its
size. A comparison group of eight contributes seven selectivity constraints
divided by eight; a group of four contributes three divided by four. Without
that, large groups would dominate the auxiliary terms, and group size varies
with how many recipes found a clip eligible — which is a property of the
*audio*, not of what should be learned from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum.grouping import (
    COMPARISON_GROUP, SEVERITY_GROUP, SEVERITY_RANK, Group,
)
from mixjudge.curriculum.targets import siglip_targets
from mixjudge.losses.opposite_issue import OPPOSITE_MARGIN, opposite_issue_loss
from mixjudge.losses.ranking import ranking_loss
from mixjudge.losses.selectivity import SELECTIVITY_MARGIN, selectivity_loss
from mixjudge.losses.state_matching import (
    INIT_BIAS, INIT_LOG_SCALE, infonce_loss, state_matching_loss,
)

#: The submitted weights. Recovered from the canonical arm's own command line,
#: not from memory — `--lam-ord 0.3 --lam-sel 0.1 --lam-comp 0.1`.
#:
#: The research repository discloses that these are **not test-independent**:
#: they were grid-selected on a since-retired corpus, and every later decision
#: to retain them was made while viewing frozen test-corpus results. The paper
#: reports them as set heuristically.
WEIGHTS = {
    "state_matching": 1.0,
    "ranking": 0.3,
    "selectivity": 0.1,
    "opposite_issue": 0.1,
}


@dataclass
class ObjectiveBreakdown:
    """Every term of one batch's objective, and what fired.

    `total` is reconstructible from the parts exactly:

        total == sum(weights[name] * terms[name] for name in terms)

    which `check_decomposition` asserts.
    """

    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    weights: dict[str, float]
    counts: dict[str, int] = field(default_factory=dict)

    def weighted(self) -> dict[str, torch.Tensor]:
        """Each term after its weight, for comparing their relative scale."""
        return {name: self.weights[name] * value
                for name, value in self.terms.items()}

    def check_decomposition(self, tolerance: float = 1e-6) -> None:
        """Raise unless `total` equals the weighted sum of its parts."""
        rebuilt = sum(self.weighted().values())
        gap = float(abs(rebuilt - self.total).detach())
        if gap > tolerance:
            raise AssertionError(
                f"the objective does not decompose: total "
                f"{float(self.total.detach()):.9f} but the weighted sum of its "
                f"terms is {float(rebuilt.detach()):.9f} "
                f"(difference {gap:.3e})")

    def __repr__(self) -> str:
        parts = ", ".join(f"{name}={float(value.detach()):.6f}"
                          for name, value in self.terms.items())
        return (f"ObjectiveBreakdown("
                f"total={float(self.total.detach()):.6f}, {parts})")


def issue_of_record(record: dict) -> str | None:
    """The issue a record carries, or `None` if it carries none.

    `clean` and a record with no issue field both return `None`, which excludes
    the state from the auxiliary terms. Only state matching sees every state.
    """
    issue = record.get("dimension")
    if not issue or issue == iss.CLEAN:
        return None
    return issue


def full_objective(
    audio_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    anchor_scores: torch.Tensor,
    records: list[dict],
    groups: list[Group],
    batch_index: dict[int, int] | None = None,
    weights: dict[str, float] | None = None,
    log_scale: torch.Tensor | float = INIT_LOG_SCALE,
    bias: torch.Tensor | float = INIT_BIAS,
    state_matching: str = "siglip",
    normalize_auxiliary: bool = True,
    panel: tuple[str, ...] | None = None,
) -> ObjectiveBreakdown:
    """Compute the full objective for one batch.

    Args:
        audio_embeddings: `(n, d)` normalized state embeddings, in batch order.
        text_embeddings: `(n, d)` normalized caption embeddings, in batch order.
        anchor_scores: `(n, n_issues)` similarity of each state to each issue
            anchor. The auxiliary terms read this, never the sampled captions:
            batch-sampled text does not guarantee coverage of every issue, so
            the anchors are the stable axis.
        records: one record per batch element, in batch order.
        groups: the batch's groups. Their `members` index `records`.
        batch_index: maps a record index to its row in the embeddings, for the
            case where `groups` index a corpus rather than the batch. Defaults
            to the identity.
        weights: defaults to the submitted `WEIGHTS`.
        log_scale, bias: SigLIP's learnable scale and bias.
        state_matching: `"siglip"` (submitted) or `"infonce"` (the Table 2
            control).
        normalize_auxiliary: reproduce the source's per-group normalization.
            `False` gives the printed equations' per-constraint form.
        panel: the anchor panel's issue order. Defaults to the curriculum's.

    Returns:
        An `ObjectiveBreakdown`.
    """
    weights = dict(weights or WEIGHTS)
    panel = panel or iss.issues()
    if anchor_scores.shape[0] != audio_embeddings.shape[0]:
        raise ValueError(
            f"anchor_scores has {anchor_scores.shape[0]} rows but the batch "
            f"has {audio_embeddings.shape[0]} states")
    if anchor_scores.shape[1] != len(panel):
        raise ValueError(
            f"anchor_scores has {anchor_scores.shape[1]} columns but the panel "
            f"names {len(panel)} issues")
    if len(records) != audio_embeddings.shape[0]:
        raise ValueError(
            f"got {len(records)} records for a batch of "
            f"{audio_embeddings.shape[0]}")

    row = batch_index or {i: i for i in range(len(records))}
    index = {name: i for i, name in enumerate(panel)}

    if state_matching == "siglip":
        base = state_matching_loss(
            audio_embeddings, text_embeddings,
            torch.as_tensor(siglip_targets(records),
                            dtype=audio_embeddings.dtype,
                            device=audio_embeddings.device),
            log_scale=log_scale, bias=bias)
    elif state_matching == "infonce":
        base = infonce_loss(audio_embeddings, text_embeddings)
    else:
        raise ValueError(
            f"state_matching must be 'siglip' or 'infonce', got "
            f"{state_matching!r}")

    zero = audio_embeddings.new_zeros(())
    rank_total, sel_total, opp_total = zero, zero.clone(), zero.clone()
    counts = {"severity_groups": 0, "comparison_groups": 0,
              "ranking_pairs": 0, "selectivity_constraints": 0,
              "opposite_constraints": 0}

    for group in groups:
        # `group.members` index whatever list the groups were built from — a
        # corpus, typically — while `records` and the embeddings are in batch
        # order. Everything below reads through `rows`, never through
        # `group.members` directly: mixing the two indexes the wrong list, and
        # it happens to work whenever the mapping is the identity, which is
        # exactly how it survives a narrow test.
        rows = [row[i] for i in group.members]
        members = [records[r] for r in rows]

        if group.kind == SEVERITY_GROUP:
            # The issue comes from the group's most severe member, which is the
            # last one: the ladder is one recipe, so every degraded rung shares
            # an issue, and the clean rung names none.
            issue = issue_of_record(members[-1])
            if issue is None:
                continue
            counts["severity_groups"] += 1
            scores = anchor_scores[rows, index[issue]]
            ranks = [SEVERITY_RANK[r["severity"]] for r in members]
            rank_total = rank_total + ranking_loss(
                scores, ranks, normalize=normalize_auxiliary)
            counts["ranking_pairs"] += sum(
                1 for i in range(len(ranks)) for j in range(len(ranks))
                if ranks[i] > ranks[j])

        elif group.kind == COMPARISON_GROUP:
            counts["comparison_groups"] += 1
            scores = anchor_scores[rows]
            issues = [issue_of_record(r) for r in members]
            indices = [None if name is None else index[name]
                       for name in issues]
            sel_total = sel_total + selectivity_loss(
                scores, indices, clean_position=0,
                margin=SELECTIVITY_MARGIN, normalize=normalize_auxiliary)
            opp_total = opp_total + opposite_issue_loss(
                scores, issues, clean_position=0, margin=OPPOSITE_MARGIN,
                normalize=normalize_auxiliary, panel=panel)
            counts["selectivity_constraints"] += sum(
                1 for i, name in enumerate(issues) if i and name is not None)
            counts["opposite_constraints"] += sum(
                1 for i, name in enumerate(issues)
                if i and name is not None and iss.opposite_of(name) is not None)

    terms = {"state_matching": base, "ranking": rank_total,
             "selectivity": sel_total, "opposite_issue": opp_total}
    total = sum(weights[name] * value for name, value in terms.items())
    return ObjectiveBreakdown(total=total, terms=terms, weights=weights,
                              counts=counts)


__all__ = ["WEIGHTS", "ObjectiveBreakdown", "issue_of_record",
           "full_objective"]

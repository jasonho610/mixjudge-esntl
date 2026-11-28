"""State identity, SigLIP targets, and ranking pairs.

Paper, Section 3.1:

    Audio state and caption pairs sharing the same recipe and nominal severity
    are positive, including pairs from different clips; all other pairs are
    negative. This dense supervision encourages audio-text correspondence for
    curriculum states while reducing reliance on musical content.

The phrase "including pairs from different clips" is what makes this more than
a diagonal objective. Two clips rendered with `muddy_tone` at `medium` are the
*same state* as far as the text is concerned, so matching them is what pushes
the model toward the issue and away from the song.

This module computes the targets. `mixjudge.losses` consumes them.
"""

from __future__ import annotations

import numpy as np

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum.grouping import SEVERITY_RANK, Group

#: The submitted state identity. Two states are the same iff they share a
#: recipe **and** a nominal severity.
#:
#: The clean state needs no special case: its `(recipe, severity)` is
#: `("clean", "clean")`, so clean states match each other across clips exactly
#: as degraded states do.
STATE_IDENTITY = "recipe_severity"

#: Identity rules the research implementation also implements, as post-paper
#: ablations. They are named here so this package cannot silently adopt one,
#: and so a reader who meets them elsewhere knows what they are.
POST_PAPER_IDENTITIES = {
    "issue": "same issue, ignoring recipe and severity — 12 identities",
    "issue_severity": "same issue and severity, ignoring which recipe",
}


def state_identity(record: dict) -> tuple[str, str]:
    """The submitted state identity of one record: `(recipe, severity)`."""
    return record["recipe"], record["severity"]


def issue_identity(record: dict) -> str:
    """Post-paper ablation identity: the issue alone. Not the paper's rule."""
    return record.get("dimension") or iss.CLEAN


def issue_severity_identity(record: dict) -> tuple[str, str]:
    """Post-paper ablation identity: `(issue, severity)`. Not the paper's rule.

    `clean` is canonicalized to `("clean", "clean")` whatever the record's own
    severity field says, so a later data change cannot silently alter clean's
    identity here.
    """
    issue = record.get("dimension") or iss.CLEAN
    if issue == iss.CLEAN:
        return iss.CLEAN, iss.CLEAN
    return issue, record["severity"]


IDENTITY_FUNCTIONS = {
    "recipe_severity": state_identity,
    "issue": issue_identity,
    "issue_severity": issue_severity_identity,
}


def siglip_targets(records: list[dict],
                   identity: str = STATE_IDENTITY) -> np.ndarray:
    """The pairwise sigmoid target matrix for one batch.

    `+1` where the audio state and the caption describe the same state, `-1`
    otherwise. Unlike a diagonal-only objective, a row can carry several
    positives — which is the point of using a pairwise sigmoid loss here.

    Args:
        records: the batch's records, in batch order.
        identity: which identity rule. Defaults to the submitted one; the other
            two are post-paper ablations.

    Returns:
        An `(n, n)` float array of +1 and -1.
    """
    if identity not in IDENTITY_FUNCTIONS:
        raise KeyError(
            f"{identity!r} is not an identity rule; known: "
            f"{', '.join(IDENTITY_FUNCTIONS)}. The submitted rule is "
            f"{STATE_IDENTITY!r}.")
    keys = [IDENTITY_FUNCTIONS[identity](r) for r in records]
    n = len(keys)
    targets = np.full((n, n), -1.0)
    for i in range(n):
        for j in range(n):
            if keys[i] == keys[j]:
                targets[i, j] = 1.0
    return targets


def ranking_pairs(group: Group, records: list[dict]) -> list[tuple[int, int]]:
    """Every ordered pair in a severity group whose first member is stronger.

    Paper Equation 4 uses "every ordered pair in a severity group, including
    clean-to-degraded comparisons" — which is why `clean` has severity rank 0
    rather than sitting outside the ordering.

    Returned as positions *within the group*, not corpus indices, because that
    is what indexes the group's score vector.
    """
    ranks = [SEVERITY_RANK[records[i]["severity"]] for i in group.members]
    return [(i, j) for i in range(len(ranks)) for j in range(len(ranks))
            if ranks[i] > ranks[j]]


def severity_ranks(group: Group, records: list[dict]) -> list[int]:
    """The severity rank of each group member, in group order."""
    return [SEVERITY_RANK[records[i]["severity"]] for i in group.members]


def format_target_matrix(targets: np.ndarray, records: list[dict],
                         identity: str = STATE_IDENTITY) -> str:
    """Render a target matrix as a labelled grid.

    Tensor indices are useless when a target matrix is wrong — you need to see
    *which pair* is mislabelled. Test failures print this rather than the raw
    array.
    """
    keys = [IDENTITY_FUNCTIONS[identity](r) for r in records]
    labels = [f"{k[0]}/{k[1]}" if isinstance(k, tuple) else str(k)
              for k in keys]
    width = max(len(label) for label in labels) + 1

    lines = [f"state identity: {identity}", ""]
    header = " " * (width + 3) + "".join(f"{i:>3}" for i in range(len(labels)))
    lines.append(header)
    for i, label in enumerate(labels):
        row = "".join(" +1" if targets[i, j] > 0 else "  ."
                      for j in range(len(labels)))
        lines.append(f"{label:>{width}} {i:>2} {row}")
    lines.append("")
    lines.append("+1 = positive pair (same state); . = negative")
    return "\n".join(lines)


def positives_per_row(targets: np.ndarray) -> list[int]:
    """How many positives each row carries, diagonal included."""
    return [int((row > 0).sum()) for row in targets]


__all__ = [
    "STATE_IDENTITY", "POST_PAPER_IDENTITIES", "IDENTITY_FUNCTIONS",
    "state_identity", "issue_identity", "issue_severity_identity",
    "siglip_targets", "ranking_pairs", "severity_ranks",
    "format_target_matrix", "positives_per_row",
]

"""Issue evidence: what MixJudge reports about a mix state.

Paper, Section 4.3:

    For candidate A, let q_0 denote the clean-state description. The evidence
    for issue i is e_i(A) = s(A, q_i) - s(A, q_0). We form two selection
    policies: mean evidence summarizes the 11 evidence values, while maximum
    evidence uses the strongest issue evidence. Each policy selects the
    candidate with the lowest aggregate value.

---

## What evidence is, and what it is not

It is **clean-relative evidence for comparing versions of the same clip.**

The subtraction is the whole point. A raw similarity `s(A, q_i)` carries
whatever the clip's own baseline happens to be — its instrumentation, its
recording, its singer. Subtracting the clean-state similarity removes that
baseline, which is what makes two versions of one clip comparable.

It is **not a probability.** Nothing bounds it to [0, 1] and nothing
calibrates it. A value of 0.4 does not mean "40% muddy".

It is **not a cross-song quality meter.** Two different songs have two
different baselines, and nothing aligns them. Comparing one song's evidence
against another's is not a comparison of anything.

Lower aggregate evidence is better — it means less of any named issue relative
to the clean reference. Both policies therefore *minimize*.

## A naming note

The research implementation calls this aggregate `problemness`. That word
appears nowhere in the paper and is not used here. It also computes two
further aggregates, `mean` and `maxfault`, which are the same summaries
*without* the clean-relative subtraction. Those are **not** the paper's
policies: `recovery_median_mean` = .741 in particular is not the paper's
`R_med` of .665. `aggregate_without_clean_reference` exists only so a reader
who meets those numbers elsewhere can reproduce and recognize them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mixjudge.curriculum import issues as iss

#: The two selection policies the paper reports.
POLICIES = ("mean", "max")

#: Policy name → the research implementation's aggregate key, for anyone
#: cross-reading a published result file.
RESEARCH_KEYS = {"mean": "mean_margin", "max": "margin"}


@dataclass(frozen=True)
class Evidence:
    """One state's issue evidence, with the similarities it came from."""

    per_issue: dict[str, float]
    clean_similarity: float
    similarities: dict[str, float]

    @property
    def mean(self) -> float:
        """Mean evidence over the 11 issues."""
        return float(np.mean(list(self.per_issue.values())))

    @property
    def max(self) -> float:
        """The strongest single issue's evidence."""
        return max(self.per_issue.values())

    @property
    def strongest_issue(self) -> str:
        """Which issue carries the most evidence."""
        return max(self.per_issue, key=self.per_issue.get)

    def aggregate(self, policy: str) -> float:
        if policy not in POLICIES:
            raise KeyError(
                f"{policy!r} is not a selection policy; the paper reports "
                f"{' and '.join(POLICIES)}")
        return self.mean if policy == "mean" else self.max

    def ranked(self) -> list[tuple[str, float]]:
        """Issues by evidence, strongest first."""
        return sorted(self.per_issue.items(), key=lambda kv: -kv[1])


def issue_evidence(similarities: dict[str, float],
                   clean_similarity: float) -> dict[str, float]:
    """`e_i(A) = s(A, q_i) - s(A, q_0)` for each issue.

    Args:
        similarities: `s(A, q_i)` per issue — what
            `MixJudge.score_issues` returns.
        clean_similarity: `s(A, q_0)`, against the clean-state description.

    Returns:
        One evidence value per issue, in the panel's order.
    """
    require_full_panel(similarities)
    return {issue: similarities[issue] - clean_similarity
            for issue in iss.issues()}


def evidence_for(similarities: dict[str, float],
                 clean_similarity: float) -> Evidence:
    """Issue evidence as an `Evidence`, carrying its inputs along."""
    return Evidence(
        per_issue=issue_evidence(similarities, clean_similarity),
        clean_similarity=float(clean_similarity),
        similarities=dict(similarities),
    )


def evidence_policies(evidence: dict[str, float]) -> dict[str, float]:
    """Both aggregates: `{"mean": ..., "max": ...}`.

    Lower is better under both, so a selector minimizes.
    """
    values = list(evidence.values())
    if not values:
        raise ValueError("no evidence values to aggregate")
    return {"mean": float(np.mean(values)), "max": float(max(values))}


def aggregate(evidence: dict[str, float], policy: str = "mean") -> float:
    """One aggregate by name."""
    if policy not in POLICIES:
        raise KeyError(
            f"{policy!r} is not a selection policy; the paper reports "
            f"{' and '.join(POLICIES)}")
    return evidence_policies(evidence)[policy]


def aggregate_without_clean_reference(
        similarities: dict[str, float]) -> dict[str, float]:
    """The same summaries with no clean-relative subtraction.

    **Not the paper's policies.** Provided only so a reader who encounters the
    research implementation's `mean` and `maxfault` keys — or a published
    number computed from them — can reproduce and recognize them. Using these
    to select is a different experiment than the one the paper reports.
    """
    values = list(similarities.values())
    if not values:
        raise ValueError("no similarities to aggregate")
    return {"mean": float(np.mean(values)), "maxfault": float(max(values))}


def all_aggregates(similarities: dict[str, float],
                   clean_similarity: float | None) -> dict[str, float]:
    """All four aggregates the research implementation computes.

    Keyed by its names, for comparing against a published result file:

    - `mean_margin` — the paper's **mean evidence**
    - `margin` — the paper's **maximum evidence**
    - `mean`, `maxfault` — the same summaries without the subtraction, which
      the paper does not report

    `clean_similarity=None` collapses the clean-relative pair onto their raw
    counterparts, which is what the research implementation does for a scorer
    that has no clean-text analogue.
    """
    values = list(similarities.values())
    maxfault, mean = max(values), float(np.mean(values))
    if clean_similarity is None:
        return {"maxfault": maxfault, "margin": maxfault,
                "mean": mean, "mean_margin": mean}
    return {"maxfault": maxfault, "margin": maxfault - clean_similarity,
            "mean": mean, "mean_margin": mean - clean_similarity}


def require_full_panel(similarities: dict[str, float]) -> None:
    """Raise unless every one of the 11 issues is scored.

    A partial panel would silently change both aggregates — a mean over nine
    issues is not the paper's mean evidence — so it is refused rather than
    tolerated.
    """
    expected = set(iss.issues())
    got = set(similarities)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise KeyError(
            f"issue evidence needs all {len(expected)} issues. "
            + (f"Missing: {missing}. " if missing else "")
            + (f"Unexpected: {extra}." if extra else ""))


__all__ = [
    "POLICIES", "RESEARCH_KEYS", "Evidence",
    "issue_evidence", "evidence_for", "evidence_policies", "aggregate",
    "aggregate_without_clean_reference", "all_aggregates",
    "require_full_panel",
]

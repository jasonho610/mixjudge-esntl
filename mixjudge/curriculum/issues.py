"""The curriculum's vocabulary: 11 issues plus clean, and their anchors.

Paper, Section 2. A **clip** is a 10-second vocal-and-backing excerpt, an
**issue** names an audible problem, a **recipe** is signal processing that
instantiates an issue, and a **state** is one processed version of a clip.

The vocabulary itself lives in `curriculum.yaml`, generated from the research
implementation rather than transcribed, and mirrored at
`configs/curriculum.yaml` for readers browsing the repository. This module is
the typed API over it. Nothing here imports NumPy, torch, or pedalboard.

Two things a reader should not get wrong:

`clean` means no injected problem, not a universally optimal mix. The 11 issues
are a teaching vocabulary, not an exhaustive account of mixing quality.

`ISSUES` order is load-bearing. It is the order of the issue-anchor panel, so
every per-issue score vector is indexed by it, and reordering it silently
changes what `issue_evidence` returns.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import yaml

#: The curriculum vocabulary, shipped inside the package so it resolves after
#: `pip install` from any working directory. `configs/curriculum.yaml` in the
#: repository is a byte-identical mirror for readers browsing the source;
#: `scripts/build_curriculum_config.py --check` verifies the two agree.
CONFIG_PATH = Path(__file__).resolve().parent / "curriculum.yaml"

#: The label for a state with no injected problem.
CLEAN = "clean"


@functools.lru_cache(maxsize=1)
def _config() -> dict:
    """The curriculum config, parsed once.

    Resolved relative to the installed package, so it works from any working
    directory. A missing config is a packaging error, not a user error, and
    says so.
    """
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"curriculum config not found at {CONFIG_PATH}. The package was "
            f"installed without its curriculum.yaml package data; reinstall "
            f"from a complete checkout.")
    return yaml.safe_load(CONFIG_PATH.read_text())


@dataclass(frozen=True)
class OppositePair:
    """Two issues that point opposite ways along one perceptual axis."""

    axis: str
    poles: tuple[str, str]

    def other(self, issue: str) -> str:
        """The pole facing the other way."""
        a, b = self.poles
        if issue == a:
            return b
        if issue == b:
            return a
        raise KeyError(f"{issue!r} is not a pole of the {self.axis} axis")


def issues() -> tuple[str, ...]:
    """The 11 issue labels, in panel order.

    Panel order is the order every per-issue score vector uses.
    """
    return tuple(_config()["issues"])


def states() -> tuple[str, ...]:
    """The 11 issues plus `clean` — every label the curriculum can assign."""
    return (*issues(), CLEAN)


def severities() -> tuple[str, ...]:
    """The three degradation strengths, weakest first."""
    return tuple(_config()["severities"])


def opposite_pairs() -> tuple[OppositePair, ...]:
    """The five opposite pairs, one per perceptual axis."""
    return tuple(OppositePair(axis=p["axis"], poles=tuple(p["poles"]))
                 for p in _config()["opposite_pairs"])


def opposite_of(issue: str) -> str | None:
    """The issue that points the other way, or None if there is no opposite.

    `masking` returns None, and that is correct rather than missing: it is a
    one-sided relational problem with no natural opposite in text vocabulary,
    so the paper declines to force a twelfth symmetric label. It is excluded
    from the opposite-issue loss and from opposite-issue scoring for the same
    reason.
    """
    require_issue(issue)
    for pair in opposite_pairs():
        if issue in pair.poles:
            return pair.other(issue)
    return None


def axis_of(issue: str) -> str | None:
    """The perceptual axis an issue sits on, or None if it is unpaired."""
    require_issue(issue)
    for pair in opposite_pairs():
        if issue in pair.poles:
            return pair.axis
    return None


def unpaired_issues() -> tuple[str, ...]:
    """Issues with no named opposite. `masking`, and only `masking`."""
    return tuple(_config()["unpaired_issues"])


def anchors() -> dict[str, str]:
    """One fixed, degree-neutral sentence per issue, in panel order.

    These are the stable comparison axis for the selectivity and
    opposite-issue losses, and the query panel for issue evidence. They carry
    no severity language, which is what makes them usable as a fixed axis while
    batch-sampled captions vary.
    """
    cfg = _config()
    return {issue: cfg["anchors"][issue] for issue in issues()}


def clean_anchor() -> str:
    """`q_0`, the clean-state description that issue evidence subtracts."""
    return _config()["clean_anchor"]


def anchor_panel() -> tuple[tuple[str, str], ...]:
    """`((issue, anchor), ...)` in panel order, for building a query matrix."""
    return tuple(anchors().items())


def eval_template(issue: str, severity: str = CLEAN) -> str:
    """The canonical evaluation query sentence for one issue and severity.

    Deliberately not a training caption. These are source-agnostic ("the
    instrument"), constant across runs, and carry no variant selection.

    Keeping the two pools apart is load-bearing, not stylistic. The research
    implementation records an incident in which an evaluation pool whose query
    text had been copied from the training captions measured in-distribution
    recall for one checkpoint and out-of-distribution generalization for
    another; the apparent capability collapse was a metric artifact. If you
    write a new query pool, do not source it from `mixjudge.curriculum.captions`.
    """
    cfg = _config()
    if issue == CLEAN or severity == CLEAN:
        return cfg["eval_templates"][CLEAN]
    require_issue(issue)
    require_severity(severity)
    return cfg["eval_templates"][f"{issue}_{severity}"]


def eval_templates() -> dict[str, str]:
    """Every evaluation query sentence, keyed `clean` or `issue_severity`."""
    return dict(_config()["eval_templates"])


def require_issue(issue: str) -> None:
    """Raise unless `issue` is one of the 11. Never silently accepts a typo."""
    if issue not in issues():
        raise KeyError(
            f"{issue!r} is not a curriculum issue. The 11 are: "
            f"{', '.join(issues())}. Use {CLEAN!r} for the undegraded state.")


def require_severity(severity: str) -> None:
    """Raise unless `severity` is mild, medium, or severe."""
    if severity not in severities():
        raise KeyError(f"{severity!r} is not a severity; "
                       f"expected one of {', '.join(severities())}")


__all__ = [
    "CLEAN", "CONFIG_PATH", "OppositePair",
    "issues", "states", "severities",
    "opposite_pairs", "opposite_of", "axis_of", "unpaired_issues",
    "anchors", "clean_anchor", "anchor_panel",
    "eval_template", "eval_templates",
    "require_issue", "require_severity",
]

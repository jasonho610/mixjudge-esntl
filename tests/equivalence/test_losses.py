"""Phase 5 equivalence: every loss term against the frozen source values.

The golden records each term, the combined objective, the per-constraint
detail, and the fixed inputs they were computed from, so these comparisons are
against the arithmetic that trained the released checkpoint — not against a
re-derivation of the paper's equations.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum.grouping import (
    COMPARISON_GROUP, SEVERITY_GROUP, Group,
)
from mixjudge.curriculum.targets import siglip_targets
from mixjudge.losses import objective as O
from mixjudge.losses.opposite_issue import opposite_issue_loss
from mixjudge.losses.ranking import ranking_loss, ranking_terms
from mixjudge.losses.selectivity import selectivity_loss, selectivity_term
from mixjudge.losses.state_matching import infonce_loss, state_matching_loss

pytestmark = pytest.mark.equivalence

#: The plan's declared tolerance for this phase.
TOL = 1e-6


@pytest.fixture(scope="module")
def inputs(golden_losses):
    """The exact tensors the golden was computed from."""
    g = golden_losses["inputs"]
    return {
        "z_a": torch.tensor(g["z_a"], dtype=torch.float32),
        "z_t": torch.tensor(g["z_t"], dtype=torch.float32),
        "anchors": torch.tensor(g["anchors"], dtype=torch.float32),
        "panel": tuple(g["anchor_names"]),
        "records": g["records"],
        "spans": g["group_spans"],
        "log_scale": g["t_prime"],
        "bias": g["bias"],
        "weights": g["weights"],
        "margins": g["margins"],
        "temperature": g["infonce_temperature"],
    }


@pytest.fixture(scope="module")
def anchor_scores(inputs):
    return inputs["z_a"] @ inputs["anchors"].T


@pytest.fixture(scope="module")
def groups(inputs):
    """The golden's two groups, as this package's `Group` objects."""
    kinds = {"ladder": SEVERITY_GROUP, "comp": COMPARISON_GROUP}
    out = []
    for kind, members in inputs["spans"]:
        out.append(Group(kinds[kind], tuple(members), "fixture_clip", 0))
    return out


# ── the fixed inputs ────────────────────────────────────────────────────────

def test_the_panel_is_the_curriculums_panel(inputs):
    assert inputs["panel"] == iss.issues()


def test_the_submitted_weights_match_the_golden(inputs):
    assert O.WEIGHTS == inputs["weights"]
    assert O.WEIGHTS == {"state_matching": 1.0, "ranking": 0.3,
                         "selectivity": 0.1, "opposite_issue": 0.1}


def test_the_margins_match_the_paper(inputs, golden_losses):
    from mixjudge.losses.opposite_issue import OPPOSITE_MARGIN
    from mixjudge.losses.selectivity import SELECTIVITY_MARGIN
    assert SELECTIVITY_MARGIN == inputs["margins"]["selectivity"] == 0.05
    assert OPPOSITE_MARGIN == inputs["margins"]["opposite_issue"] == 0.10


def test_siglip_init_matches_the_golden(inputs):
    """Compared at float32, which is the precision the value actually carries.

    The source builds `t_prime` as a default-dtype torch tensor from
    `np.log(10.0)`, so the parameter the model trains is the float32 nearest to
    log 10 and the golden recorded that. This package keeps the constant in
    float64 and lets torch cast it at use. The two agree exactly once both are
    float32, and differ only in the eighth decimal before that — asserting
    equality at float64 would be asserting something neither implementation
    relies on.
    """
    from mixjudge.losses.state_matching import INIT_BIAS, INIT_LOG_SCALE
    assert np.float32(INIT_LOG_SCALE) == np.float32(inputs["log_scale"])
    assert INIT_BIAS == inputs["bias"]


# ── individual terms ────────────────────────────────────────────────────────

def test_state_matching_matches_source(inputs, golden_losses):
    targets = torch.tensor(golden_losses["siglip_target_matrix"],
                           dtype=torch.float32)
    value = state_matching_loss(inputs["z_a"], inputs["z_t"], targets,
                                log_scale=inputs["log_scale"],
                                bias=inputs["bias"])
    assert float(value) == pytest.approx(
        golden_losses["terms"]["state_matching"], abs=TOL)


def test_the_target_matrix_matches_source(inputs, golden_losses):
    built = siglip_targets(inputs["records"])
    assert np.array_equal(built,
                          np.array(golden_losses["siglip_target_matrix"]))


def test_infonce_matches_source(inputs, golden_losses):
    value = infonce_loss(inputs["z_a"], inputs["z_t"],
                         temperature=inputs["temperature"])
    assert float(value) == pytest.approx(golden_losses["terms"]["infonce"],
                                         abs=TOL)


def test_ranking_matches_source(inputs, anchor_scores, golden_losses, groups):
    from mixjudge.curriculum.targets import severity_ranks
    group = groups[0]
    issue = O.issue_of_record(inputs["records"][group.members[-1]])
    scores = anchor_scores[list(group.members), inputs["panel"].index(issue)]
    ranks = severity_ranks(group, inputs["records"])
    value = ranking_loss(scores, ranks)
    assert float(value) == pytest.approx(golden_losses["terms"]["ranking"],
                                         abs=TOL)


def test_ranking_per_pair_detail_matches_source(inputs, anchor_scores,
                                                golden_losses, groups):
    """Each ordered pair's contribution, not only their sum."""
    from mixjudge.curriculum.targets import severity_ranks
    group = groups[0]
    issue = O.issue_of_record(inputs["records"][group.members[-1]])
    scores = anchor_scores[list(group.members), inputs["panel"].index(issue)]
    ranks = severity_ranks(group, inputs["records"])

    expected = golden_losses["detail"]["ranking_pairs"]
    actual = ranking_terms(scores, ranks)
    assert len(actual) == len(expected) == \
        golden_losses["detail"]["n_ranking_pairs"]
    # The golden's per-pair values carry the source's /n^2 normalization.
    scale = len(ranks) ** 2
    for (i, j, penalty), (wi, wj, wv) in zip(actual, expected):
        assert (i, j) == (wi, wj)
        assert float(penalty) / scale == pytest.approx(wv, abs=TOL)


def test_selectivity_matches_source(inputs, anchor_scores, golden_losses,
                                    groups):
    group = groups[1]
    scores = anchor_scores[list(group.members)]
    issues = [O.issue_of_record(inputs["records"][i]) for i in group.members]
    indices = [None if n is None else inputs["panel"].index(n) for n in issues]
    value = selectivity_loss(scores, indices)
    assert float(value) == pytest.approx(golden_losses["terms"]["selectivity"],
                                         abs=TOL)


def test_selectivity_per_constraint_detail_matches_source(inputs,
                                                          anchor_scores,
                                                          golden_losses,
                                                          groups):
    group = groups[1]
    scores = anchor_scores[list(group.members)]
    clean = scores[0]
    expected = golden_losses["detail"]["selectivity"]
    assert len(expected) == \
        golden_losses["detail"]["n_selectivity_comparisons"]

    for position, want in enumerate(expected, start=1):
        issue = want["issue"]
        index = inputs["panel"].index(issue)
        deltas = scores[position] - clean
        others = torch.cat([deltas[:index], deltas[index + 1:]])
        assert float(deltas[index]) == pytest.approx(want["delta_target"],
                                                     abs=TOL)
        assert float(others.max()) == pytest.approx(want["delta_other_max"],
                                                    abs=TOL)
        term = selectivity_term(scores[position], clean, index)
        assert float(term) / len(group) == pytest.approx(want["term"], abs=TOL)


def test_opposite_issue_matches_source(inputs, anchor_scores, golden_losses,
                                       groups):
    group = groups[1]
    scores = anchor_scores[list(group.members)]
    issues = [O.issue_of_record(inputs["records"][i]) for i in group.members]
    value = opposite_issue_loss(scores, issues, panel=inputs["panel"])
    assert float(value) == pytest.approx(
        golden_losses["terms"]["opposite_issue"], abs=TOL)


def test_masking_is_skipped_by_opposite_issue(golden_losses):
    """The golden records masking as skipped; this asserts we agree."""
    skipped = [t for t in golden_losses["detail"]["opposite_issue"]
               if t.get("skipped")]
    assert [t["issue"] for t in skipped] == ["masking"]
    assert all(t["term"] == 0.0 for t in skipped)
    assert golden_losses["detail"]["n_opposite_constraints"] == \
        len(golden_losses["detail"]["opposite_issue"]) - 1


# ── the combined objective ──────────────────────────────────────────────────

def test_full_objective_matches_source(inputs, anchor_scores, golden_losses,
                                       groups):
    breakdown = O.full_objective(
        inputs["z_a"], inputs["z_t"], anchor_scores, inputs["records"], groups,
        log_scale=inputs["log_scale"], bias=inputs["bias"],
        panel=inputs["panel"])

    for name, want in golden_losses["terms"].items():
        if name in ("infonce", "total"):
            continue
        assert float(breakdown.terms[name]) == pytest.approx(want, abs=TOL), \
            name
    assert float(breakdown.total) == pytest.approx(
        golden_losses["terms"]["total"], abs=TOL)


def test_the_objective_decomposes_exactly(inputs, anchor_scores, groups):
    """total == w_sig*L_sig + w_rank*L_rank + w_sel*L_sel + w_opp*L_opp."""
    breakdown = O.full_objective(
        inputs["z_a"], inputs["z_t"], anchor_scores, inputs["records"], groups,
        log_scale=inputs["log_scale"], bias=inputs["bias"],
        panel=inputs["panel"])
    breakdown.check_decomposition(tolerance=TOL)

    rebuilt = (O.WEIGHTS["state_matching"] * breakdown.terms["state_matching"]
               + O.WEIGHTS["ranking"] * breakdown.terms["ranking"]
               + O.WEIGHTS["selectivity"] * breakdown.terms["selectivity"]
               + O.WEIGHTS["opposite_issue"]
               * breakdown.terms["opposite_issue"])
    assert float(rebuilt) == pytest.approx(float(breakdown.total), abs=TOL)


def test_constraint_counts_match_source(inputs, anchor_scores, golden_losses,
                                        groups):
    breakdown = O.full_objective(
        inputs["z_a"], inputs["z_t"], anchor_scores, inputs["records"], groups,
        log_scale=inputs["log_scale"], bias=inputs["bias"],
        panel=inputs["panel"])
    detail = golden_losses["detail"]
    assert breakdown.counts["ranking_pairs"] == detail["n_ranking_pairs"]
    assert breakdown.counts["selectivity_constraints"] == \
        detail["n_selectivity_comparisons"]
    assert breakdown.counts["opposite_constraints"] == \
        detail["n_opposite_constraints"]


def test_unnormalized_form_recovers_the_printed_equations(inputs,
                                                          anchor_scores,
                                                          golden_losses,
                                                          groups):
    """`normalize=False` gives Equations 2-4 as printed, which differ.

    Documented rather than hidden: the source normalizes per group, the paper
    does not, and the released checkpoint was trained with the former.
    """
    normalized = O.full_objective(
        inputs["z_a"], inputs["z_t"], anchor_scores, inputs["records"], groups,
        log_scale=inputs["log_scale"], bias=inputs["bias"],
        panel=inputs["panel"])
    printed = O.full_objective(
        inputs["z_a"], inputs["z_t"], anchor_scores, inputs["records"], groups,
        log_scale=inputs["log_scale"], bias=inputs["bias"],
        panel=inputs["panel"], normalize_auxiliary=False)

    ladder_size = len(groups[0])
    comp_size = len(groups[1])
    assert float(printed.terms["ranking"]) == pytest.approx(
        float(normalized.terms["ranking"]) * ladder_size ** 2, abs=TOL)
    assert float(printed.terms["selectivity"]) == pytest.approx(
        float(normalized.terms["selectivity"]) * comp_size, abs=TOL)
    assert float(printed.terms["opposite_issue"]) == pytest.approx(
        float(normalized.terms["opposite_issue"]) * comp_size, abs=TOL)
    # State matching is unaffected: it has no per-group normalization.
    assert float(printed.terms["state_matching"]) == pytest.approx(
        float(normalized.terms["state_matching"]), abs=TOL)
    # And only the normalized form reproduces the frozen total.
    assert float(normalized.total) == pytest.approx(
        golden_losses["terms"]["total"], abs=TOL)
    assert float(printed.total) != pytest.approx(
        golden_losses["terms"]["total"], abs=TOL)

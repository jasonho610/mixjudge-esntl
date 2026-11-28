"""Phase 5 properties: each loss against hand-worked examples and its contract.

The equivalence suite proves these functions reproduce the frozen values. These
tests prove they compute what the paper's equations *say* — checked against
arithmetic worked out by hand, not against another implementation — and that
they behave correctly when a constraint is satisfied, violated, permuted, or
malformed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum.grouping import (
    COMPARISON_GROUP, SEVERITY_GROUP, Group,
)
from mixjudge.losses import objective as O
from mixjudge.losses.opposite_issue import (
    OPPOSITE_MARGIN, opposite_issue_loss, opposite_issue_term,
    supervised_issues,
)
from mixjudge.losses.ranking import (
    n_ranking_pairs, ranking_loss, ranking_terms,
)
from mixjudge.losses.selectivity import (
    SELECTIVITY_MARGIN, selectivity_loss, selectivity_term,
)
from mixjudge.losses.state_matching import (
    INIT_BIAS, INIT_LOG_SCALE, infonce_loss, state_matching_loss,
)

PANEL = iss.issues()
N_ISSUES = len(PANEL)


def _unit(n, d, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, d))
    return torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                        dtype=torch.float32)


# ── state matching ──────────────────────────────────────────────────────────

def test_state_matching_against_hand_arithmetic():
    """One pair, worked by hand.

    With orthonormal basis vectors, a 1x1 batch has logit 1.0, so

        L = -log sigmoid(+1 * (exp(0) * 1.0 + 0)) = -log sigmoid(1)
    """
    audio = torch.tensor([[1.0, 0.0]])
    text = torch.tensor([[1.0, 0.0]])
    targets = torch.tensor([[1.0]])
    value = state_matching_loss(audio, text, targets, log_scale=0.0, bias=0.0)
    expected = -math.log(1 / (1 + math.exp(-1.0)))
    assert float(value) == pytest.approx(expected, abs=1e-6)


def test_state_matching_two_by_two_by_hand():
    """A 2x2 batch where both states share an identity, so all four pairs are
    positive. Orthogonal embeddings give logits [[1, 0], [0, 1]].

        L = mean(-log sig(1), -log sig(0), -log sig(0), -log sig(1))
    """
    audio = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.ones(2, 2)
    value = state_matching_loss(audio, text, targets, log_scale=0.0, bias=0.0)
    sig = lambda x: 1 / (1 + math.exp(-x))
    expected = -(math.log(sig(1.0)) * 2 + math.log(sig(0.0)) * 2) / 4
    assert float(value) == pytest.approx(expected, abs=1e-6)


def test_state_matching_rewards_agreement_with_the_targets():
    """Aligned positives and anti-aligned negatives is the best case."""
    audio = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    good_text = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    bad_text = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    targets = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    good = state_matching_loss(audio, good_text, targets)
    bad = state_matching_loss(audio, bad_text, targets)
    assert float(good) < float(bad)


def test_state_matching_is_near_zero_when_well_separated():
    """A satisfied objective costs almost nothing.

    Note what "satisfied" requires. Orthogonal embeddings are *not* enough: a
    negative pair at cosine 0 still costs log 2 per pair, because the loss asks
    negatives to be anti-aligned rather than merely uncorrelated. The bias
    exists to shift that resting point, which is why it initializes at -10.

    One dimension makes a fully-separated batch constructible: the two states
    sit at +1 and -1, so positives are at cosine +1 and negatives at -1.
    """
    audio = torch.tensor([[1.0], [-1.0]])
    text = torch.tensor([[1.0], [-1.0]])
    targets = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    value = state_matching_loss(audio, text, targets, log_scale=math.log(60.0),
                                bias=0.0)
    assert float(value) < 1e-10


def test_orthogonal_negatives_still_cost_without_the_bias():
    """The companion fact, asserted so the test above is not read too broadly."""
    audio = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    value = state_matching_loss(audio, text, targets, log_scale=math.log(60.0),
                                bias=0.0)
    # Two negatives at cosine 0 contribute log 2 each, over four pairs.
    assert float(value) == pytest.approx(2 * math.log(2) / 4, abs=1e-6)
    # The bias fixes it: at -10 the negatives sit well below zero.
    biased = state_matching_loss(audio, text, targets,
                                 log_scale=math.log(60.0), bias=-30.0)
    assert float(biased) < float(value)


def test_state_matching_rises_after_a_deliberate_violation():
    """Mislabelling one true positive as negative must cost something.

    `bias=0` rather than the default, on purpose: at the initialization values
    a cosine of exactly 1.0 gives a logit of `exp(log 10) * 1 - 10 = 0`, and
    flipping the sign of zero changes nothing. That knife edge is real but it
    is not what this test is about.
    """
    audio = _unit(6, 16, seed=1)
    text = audio.clone()
    targets = torch.eye(6) * 2 - 1
    before = state_matching_loss(audio, text, targets, bias=0.0)
    flipped = targets.clone()
    flipped[0, 0] = -1.0  # claim a true positive is negative
    after = state_matching_loss(audio, text, flipped, bias=0.0)
    assert float(after) > float(before)


def test_state_matching_is_permutation_equivariant():
    """Reordering the batch and its targets must not change the loss."""
    audio, text = _unit(5, 8, seed=2), _unit(5, 8, seed=3)
    targets = torch.eye(5) * 2 - 1
    base = state_matching_loss(audio, text, targets)
    perm = torch.tensor([3, 0, 4, 1, 2])
    permuted = state_matching_loss(audio[perm], text[perm],
                                   targets[perm][:, perm])
    assert float(permuted) == pytest.approx(float(base), abs=1e-6)


def test_state_matching_can_mark_several_positives_per_row():
    """What distinguishes it from diagonal-only InfoNCE.

    Three states share an identity. A softmax objective would push them apart;
    the sigmoid objective is satisfied by all three agreeing.
    """
    audio = torch.tensor([[1.0, 0.0]] * 3)
    text = torch.tensor([[1.0, 0.0]] * 3)
    all_positive = state_matching_loss(audio, text, torch.ones(3, 3),
                                       log_scale=math.log(30.0), bias=0.0)
    diagonal_only = state_matching_loss(audio, text, torch.eye(3) * 2 - 1,
                                        log_scale=math.log(30.0), bias=0.0)
    assert float(all_positive) < float(diagonal_only)


def test_state_matching_gradients_are_finite():
    audio = _unit(4, 12, seed=4).requires_grad_(True)
    text = _unit(4, 12, seed=5).requires_grad_(True)
    log_scale = torch.tensor(INIT_LOG_SCALE, requires_grad=True)
    bias = torch.tensor(INIT_BIAS, requires_grad=True)
    loss = state_matching_loss(audio, text, torch.eye(4) * 2 - 1,
                               log_scale=log_scale, bias=bias)
    loss.backward()
    assert torch.isfinite(loss)
    for tensor in (audio, text, log_scale, bias):
        assert tensor.grad is not None
        assert torch.all(torch.isfinite(tensor.grad))
    assert float(log_scale.grad) != 0.0, "the learnable scale got no gradient"
    assert float(bias.grad) != 0.0, "the learnable bias got no gradient"


@pytest.mark.parametrize("audio,text,targets,match", [
    (torch.zeros(0, 4), torch.zeros(0, 4), torch.zeros(0, 0), "empty batch"),
    (torch.zeros(3, 4), torch.zeros(2, 4), torch.zeros(3, 3), "but text"),
    (torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(2, 2), "targets must be"),
    (torch.zeros(3), torch.zeros(3), torch.zeros(3, 3), "expected \\(n, d\\)"),
])
def test_state_matching_rejects_malformed_input(audio, text, targets, match):
    with pytest.raises(ValueError, match=match):
        state_matching_loss(audio, text, targets)


def test_infonce_is_symmetric_and_finite():
    audio, text = _unit(4, 8, seed=6), _unit(4, 8, seed=7)
    forward = infonce_loss(audio, text)
    backward = infonce_loss(text, audio)
    assert float(forward) == pytest.approx(float(backward), abs=1e-6)
    assert torch.isfinite(forward)


def test_infonce_clamps_its_temperature():
    """A collapsing temperature cannot blow up the logits."""
    audio, text = _unit(3, 8, seed=8), _unit(3, 8, seed=9)
    assert torch.isfinite(infonce_loss(audio, text, temperature=1e-12))
    assert float(infonce_loss(audio, text, temperature=1e-12)) == \
        pytest.approx(float(infonce_loss(audio, text, temperature=1e-4)),
                      abs=1e-6)


# ── ranking ─────────────────────────────────────────────────────────────────

def test_ranking_against_hand_arithmetic():
    """Two rungs, one ordered pair, worked by hand.

    scores = [0.0, 0.5] with ranks [0, 1]: one pair (1 > 0), penalty
    softplus(-(0.5 - 0.0)) = log(1 + exp(-0.5)), normalized by n^2 = 4.
    """
    scores = torch.tensor([0.0, 0.5])
    value = ranking_loss(scores, [0, 1])
    expected = math.log1p(math.exp(-0.5)) / 4
    assert float(value) == pytest.approx(expected, abs=1e-6)


def test_ranking_counts_every_ordered_pair_including_clean():
    assert n_ranking_pairs([0, 1, 2, 3]) == 6
    assert n_ranking_pairs([0, 1]) == 1
    assert n_ranking_pairs([0]) == 0
    # Three rungs plus clean: each rung compared against clean, plus the three
    # rung-to-rung pairs.
    pairs = ranking_terms(torch.zeros(4), [0, 1, 2, 3])
    assert sum(1 for i, j, _ in pairs if j == 0) == 3


def test_ranking_is_near_zero_when_the_order_is_already_right():
    """Well-separated increasing scores cost almost nothing."""
    scores = torch.tensor([-8.0, 0.0, 8.0, 16.0])
    assert float(ranking_loss(scores, [0, 1, 2, 3])) < 1e-3


def test_ranking_rises_when_the_order_is_violated():
    correct = torch.tensor([0.0, 1.0, 2.0, 3.0])
    reversed_ = torch.tensor([3.0, 2.0, 1.0, 0.0])
    ranks = [0, 1, 2, 3]
    assert float(ranking_loss(reversed_, ranks)) > \
        float(ranking_loss(correct, ranks))


def test_ranking_penalizes_the_right_direction():
    """The penalty falls as the stronger state's score rises above the weaker."""
    ranks = [0, 1]
    values = [float(ranking_loss(torch.tensor([0.0, gap]), ranks))
              for gap in (-2.0, 0.0, 2.0, 6.0)]
    assert values == sorted(values, reverse=True)


def test_ranking_ignores_equal_ranks():
    """Two states at the same severity carry no ordering to supervise."""
    assert ranking_terms(torch.tensor([0.0, 5.0]), [2, 2]) == []
    assert float(ranking_loss(torch.tensor([0.0, 5.0]), [2, 2])) == 0.0


def test_ranking_is_invariant_to_a_constant_offset():
    """Only differences matter, so a clip's own baseline cannot affect it."""
    scores = torch.tensor([0.0, 1.0, 2.0])
    ranks = [0, 1, 2]
    base = ranking_loss(scores, ranks)
    shifted = ranking_loss(scores + 7.5, ranks)
    assert float(shifted) == pytest.approx(float(base), abs=1e-6)


def test_ranking_normalization_is_the_documented_factor():
    scores = torch.tensor([0.0, 1.0, 2.0, 3.0])
    ranks = [0, 1, 2, 3]
    normalized = ranking_loss(scores, ranks, normalize=True)
    printed = ranking_loss(scores, ranks, normalize=False)
    assert float(printed) == pytest.approx(float(normalized) * 16, abs=1e-6)


def test_ranking_gradients_are_finite():
    scores = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    loss = ranking_loss(scores, [0, 1, 2])
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.all(torch.isfinite(scores.grad))
    # The weakest rung is pushed down and the strongest up.
    assert float(scores.grad[0]) > 0
    assert float(scores.grad[-1]) < 0


@pytest.mark.parametrize("scores,ranks,match", [
    (torch.zeros(3, 2), [0, 1, 2], "1-D score vector"),
    (torch.zeros(3), [0, 1], "but 2 ranks"),
    (torch.zeros(0), [], "empty severity group"),
])
def test_ranking_rejects_malformed_input(scores, ranks, match):
    with pytest.raises(ValueError, match=match):
        ranking_loss(scores, ranks)


# ── selectivity ─────────────────────────────────────────────────────────────

def test_selectivity_against_hand_arithmetic():
    """Three issues, worked by hand.

    clean = [0, 0, 0]; degraded = [0.3, 0.1, 0.0], issue 0.
    deltas = [0.3, 0.1, 0.0]; target 0.3, best other 0.1.
    penalty = relu(0.05 - 0.3 + 0.1) = relu(-0.15) = 0.
    """
    clean = torch.zeros(3)
    degraded = torch.tensor([0.3, 0.1, 0.0])
    assert float(selectivity_term(degraded, clean, 0)) == 0.0

    # Now let another issue rise more than the injected one.
    degraded = torch.tensor([0.1, 0.3, 0.0])
    # relu(0.05 - 0.1 + 0.3) = 0.25
    assert float(selectivity_term(degraded, clean, 0)) == \
        pytest.approx(0.25, abs=1e-6)


def test_selectivity_is_exactly_at_the_margin_boundary():
    clean = torch.zeros(2)
    # target rises 0.05 more than the other: exactly the margin, so zero.
    degraded = torch.tensor([0.05, 0.0])
    assert float(selectivity_term(degraded, clean, 0)) == \
        pytest.approx(0.0, abs=1e-7)
    # A hair less, and it becomes positive.
    degraded = torch.tensor([0.04, 0.0])
    assert float(selectivity_term(degraded, clean, 0)) > 0


def test_selectivity_is_clean_relative_not_absolute():
    """A clip whose every score is high is not penalized for that.

    This is the whole point of subtracting the clean state: what matters is
    which score *moved*, which makes clips with different baselines comparable.
    """
    clean = torch.tensor([0.9, 0.9, 0.9])
    degraded = torch.tensor([1.0, 0.9, 0.9])
    assert float(selectivity_term(degraded, clean, 0)) == 0.0


def test_selectivity_rises_after_a_deliberate_violation():
    clean = torch.zeros(N_ISSUES)
    good = torch.zeros(N_ISSUES)
    good[2] = 0.5
    bad = torch.zeros(N_ISSUES)
    bad[2] = 0.1
    bad[7] = 0.6           # the wrong issue moved most
    assert float(selectivity_term(bad, clean, 2)) > \
        float(selectivity_term(good, clean, 2))


def test_selectivity_skips_the_clean_member_and_unknown_issues():
    scores = torch.zeros(4, N_ISSUES)
    scores[1, 0] = -1.0    # would be penalized if counted
    loss_with = selectivity_loss(scores, [None, 0, None, None])
    loss_without = selectivity_loss(scores, [None, None, None, None])
    assert float(loss_without) == 0.0
    assert float(loss_with) > 0.0


def test_selectivity_normalization_is_the_group_size():
    scores = torch.zeros(5, N_ISSUES)
    scores[1, 0] = -0.5
    indices = [None, 0, None, None, None]
    normalized = selectivity_loss(scores, indices, normalize=True)
    printed = selectivity_loss(scores, indices, normalize=False)
    assert float(printed) == pytest.approx(float(normalized) * 5, abs=1e-6)


def test_selectivity_is_invariant_to_reordering_the_degraded_members():
    scores = torch.zeros(4, N_ISSUES)
    scores[1, 0], scores[2, 3], scores[3, 5] = -0.2, -0.3, -0.1
    base = selectivity_loss(scores, [None, 0, 3, 5])
    perm = [0, 3, 2, 1]
    permuted = selectivity_loss(scores[perm], [None, 5, 3, 0])
    assert float(permuted) == pytest.approx(float(base), abs=1e-6)


def test_selectivity_gradients_are_finite():
    clean = torch.zeros(N_ISSUES, requires_grad=True)
    degraded = torch.full((N_ISSUES,), 0.2, requires_grad=True)
    loss = selectivity_term(degraded, clean, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.all(torch.isfinite(degraded.grad))
    assert float(degraded.grad[0]) < 0, \
        "the injected issue's score should be pushed up"


@pytest.mark.parametrize("args,match", [
    ((torch.zeros(3, 2), torch.zeros(3), 0), "1-D score vectors"),
    ((torch.zeros(3), torch.zeros(4), 0), "same anchor panel"),
    ((torch.zeros(1), torch.zeros(1), 0), "at least two issues"),
    ((torch.zeros(3), torch.zeros(3), 9), "outside a panel"),
])
def test_selectivity_rejects_malformed_input(args, match):
    with pytest.raises(ValueError, match=match):
        selectivity_term(*args)


# ── opposite issue ──────────────────────────────────────────────────────────

def test_opposite_issue_against_hand_arithmetic():
    """scores[i]=0.2, scores[opposite]=0.5: relu(0.10 - 0.2 + 0.5) = 0.40."""
    scores = torch.zeros(N_ISSUES)
    scores[0], scores[1] = 0.2, 0.5
    assert float(opposite_issue_term(scores, 0, 1)) == \
        pytest.approx(0.40, abs=1e-6)


def test_opposite_issue_is_zero_when_the_pole_wins_by_the_margin():
    scores = torch.zeros(N_ISSUES)
    scores[0], scores[1] = 0.5, 0.4   # wins by exactly 0.10
    assert float(opposite_issue_term(scores, 0, 1)) == pytest.approx(0.0,
                                                                     abs=1e-7)
    scores[0] = 0.45                   # wins by only 0.05
    assert float(opposite_issue_term(scores, 0, 1)) > 0


def test_opposite_issue_rises_as_the_wrong_pole_gains():
    values = []
    for rival in (0.0, 0.3, 0.6, 0.9):
        scores = torch.zeros(N_ISSUES)
        scores[0], scores[1] = 0.5, rival
        values.append(float(opposite_issue_term(scores, 0, 1)))
    assert values == sorted(values)


def test_opposite_issue_is_not_clean_relative():
    """It compares two scores on the same state, so a baseline cancels."""
    low = torch.zeros(N_ISSUES)
    low[0], low[1] = 0.2, 0.5
    high = low + 0.8
    assert float(opposite_issue_term(low, 0, 1)) == \
        pytest.approx(float(opposite_issue_term(high, 0, 1)), abs=1e-6)


def test_masking_is_excluded_from_opposite_issue_supervision():
    """The paper omits masking for lack of an opposite label."""
    assert iss.opposite_of("masking") is None
    assert "masking" not in supervised_issues()
    assert len(supervised_issues()) == 10

    scores = torch.full((1, N_ISSUES), 0.5)
    # A masking state alone contributes exactly nothing, however its scores sit.
    assert float(opposite_issue_loss(scores, ["masking"],
                                     clean_position=-1)) == 0.0

    # And in a group, only the paired issues contribute.
    group_scores = torch.zeros(3, N_ISSUES)
    group_scores[1, PANEL.index("too_quiet")] = 1.0   # violates too_loud
    group_scores[2, :] = 1.0                           # masking, any scores
    with_masking = opposite_issue_loss(
        group_scores, [None, "too_loud", "masking"])
    without = opposite_issue_loss(group_scores, [None, "too_loud", None])
    assert float(with_masking) == pytest.approx(float(without), abs=1e-7)


def test_opposite_issue_term_returns_zero_for_a_none_opposite():
    scores = torch.full((N_ISSUES,), 0.5)
    assert float(opposite_issue_term(scores, 0, None)) == 0.0


def test_opposite_issue_normalization_is_the_group_size():
    scores = torch.zeros(4, N_ISSUES)
    scores[1, PANEL.index("too_quiet")] = 0.5
    issues = [None, "too_loud", None, None]
    normalized = opposite_issue_loss(scores, issues, normalize=True)
    printed = opposite_issue_loss(scores, issues, normalize=False)
    assert float(printed) == pytest.approx(float(normalized) * 4, abs=1e-6)


def test_opposite_issue_gradients_are_finite():
    scores = torch.zeros(N_ISSUES, requires_grad=True)
    loss = opposite_issue_term(scores, 0, 1)
    loss.backward()
    assert torch.isfinite(loss)
    assert float(scores.grad[0]) < 0, "the correct pole should be pushed up"
    assert float(scores.grad[1]) > 0, "the opposite pole should be pushed down"


def test_opposite_issue_rejects_malformed_input():
    with pytest.raises(ValueError, match="1-D score vector"):
        opposite_issue_term(torch.zeros(2, 3), 0, 1)
    with pytest.raises(ValueError, match="outside a panel"):
        opposite_issue_term(torch.zeros(3), 7, 1)
    with pytest.raises(ValueError, match="cannot be its own opposite"):
        opposite_issue_term(torch.zeros(3), 1, 1)


# ── the combined objective ──────────────────────────────────────────────────

@pytest.fixture
def batch():
    """A minimal batch: one severity group, one comparison group."""
    records = [
        {"recipe": "clean", "severity": "clean", "dimension": "clean",
         "song_id": "a", "segment_start": 0},
        {"recipe": "muddy_tone", "severity": "mild", "dimension": "muddy",
         "song_id": "a", "segment_start": 0},
        {"recipe": "muddy_tone", "severity": "severe", "dimension": "muddy",
         "song_id": "a", "segment_start": 0},
        {"recipe": "clean", "severity": "clean", "dimension": "clean",
         "song_id": "b", "segment_start": 0},
        {"recipe": "harsh_presence", "severity": "medium",
         "dimension": "harsh", "song_id": "b", "segment_start": 0},
        {"recipe": "masking_static", "severity": "medium",
         "dimension": "masking", "song_id": "b", "segment_start": 0},
        {"recipe": "thin_body_deficit", "severity": "medium",
         "dimension": "thin", "song_id": "b", "segment_start": 0},
    ]
    groups = [Group(SEVERITY_GROUP, (0, 1, 2), "a", 0),
              Group(COMPARISON_GROUP, (3, 4, 5, 6), "b", 0)]
    return records, groups


def test_objective_decomposes_exactly(batch):
    records, groups = batch
    n = len(records)
    breakdown = O.full_objective(
        _unit(n, 16, seed=10), _unit(n, 16, seed=11),
        torch.tensor(np.random.default_rng(12).standard_normal((n, N_ISSUES)),
                     dtype=torch.float32),
        records, groups)
    breakdown.check_decomposition(tolerance=1e-6)
    assert set(breakdown.terms) == set(O.WEIGHTS)


def test_objective_detects_a_broken_decomposition(batch):
    records, groups = batch
    n = len(records)
    breakdown = O.full_objective(
        _unit(n, 16, seed=13), _unit(n, 16, seed=14),
        torch.zeros(n, N_ISSUES), records, groups)
    breakdown.total = breakdown.total + 1.0
    with pytest.raises(AssertionError, match="does not decompose"):
        breakdown.check_decomposition()


def test_objective_counts_what_actually_fired(batch):
    records, groups = batch
    n = len(records)
    breakdown = O.full_objective(
        _unit(n, 16, seed=15), _unit(n, 16, seed=16),
        torch.zeros(n, N_ISSUES), records, groups)
    counts = breakdown.counts
    assert counts["severity_groups"] == 1
    assert counts["comparison_groups"] == 1
    assert counts["ranking_pairs"] == 3           # clean, mild, severe
    assert counts["selectivity_constraints"] == 3  # harsh, masking, thin
    assert counts["opposite_constraints"] == 2     # masking has no opposite


def test_a_batch_with_no_groups_reduces_to_state_matching(batch):
    records, _ = batch
    n = len(records)
    breakdown = O.full_objective(
        _unit(n, 16, seed=17), _unit(n, 16, seed=18),
        torch.zeros(n, N_ISSUES), records, groups=[])
    assert float(breakdown.terms["ranking"]) == 0.0
    assert float(breakdown.terms["selectivity"]) == 0.0
    assert float(breakdown.terms["opposite_issue"]) == 0.0
    assert float(breakdown.total) == pytest.approx(
        float(breakdown.terms["state_matching"]), abs=1e-7)


def test_objective_gradients_reach_every_trainable_input(batch):
    records, groups = batch
    n = len(records)
    audio = _unit(n, 16, seed=19).requires_grad_(True)
    text = _unit(n, 16, seed=20).requires_grad_(True)
    anchors = torch.tensor(
        np.random.default_rng(21).standard_normal((n, N_ISSUES)),
        dtype=torch.float32, requires_grad=True)
    log_scale = torch.tensor(INIT_LOG_SCALE, requires_grad=True)
    bias = torch.tensor(INIT_BIAS, requires_grad=True)

    breakdown = O.full_objective(audio, text, anchors, records, groups,
                                 log_scale=log_scale, bias=bias)
    breakdown.total.backward()

    assert torch.isfinite(breakdown.total)
    for name, tensor in (("audio", audio), ("text", text),
                         ("anchors", anchors), ("log_scale", log_scale),
                         ("bias", bias)):
        assert tensor.grad is not None, name
        assert torch.all(torch.isfinite(tensor.grad)), name
    assert torch.any(anchors.grad != 0), \
        "the auxiliary terms produced no gradient on the anchor scores"


def test_objective_rejects_mismatched_shapes(batch):
    records, groups = batch
    n = len(records)
    with pytest.raises(ValueError, match="anchor_scores has"):
        O.full_objective(_unit(n, 8, seed=22), _unit(n, 8, seed=23),
                         torch.zeros(n - 1, N_ISSUES), records, groups)
    with pytest.raises(ValueError, match="columns but the panel"):
        O.full_objective(_unit(n, 8, seed=24), _unit(n, 8, seed=25),
                         torch.zeros(n, 3), records, groups)
    with pytest.raises(ValueError, match="records for a batch"):
        O.full_objective(_unit(n, 8, seed=26), _unit(n, 8, seed=27),
                         torch.zeros(n, N_ISSUES), records[:-1], groups)


def test_objective_rejects_an_unknown_state_matching_mode(batch):
    records, groups = batch
    n = len(records)
    with pytest.raises(ValueError, match="must be 'siglip' or 'infonce'"):
        O.full_objective(_unit(n, 8, seed=28), _unit(n, 8, seed=29),
                         torch.zeros(n, N_ISSUES), records, groups,
                         state_matching="arcface")


def test_issue_of_record_excludes_clean():
    assert O.issue_of_record({"dimension": "muddy"}) == "muddy"
    assert O.issue_of_record({"dimension": "clean"}) is None
    assert O.issue_of_record({}) is None

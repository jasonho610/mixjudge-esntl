"""Phase 7 properties: what evidence and menu selection must guarantee.

The load-bearing one is `test_selection_cannot_see_the_professional_version`.
Everything else in menu selection is only meaningful if the target is genuinely
hidden until after the pick, so that is asserted at the API boundary rather
than trusted.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from mixjudge.curriculum import issues as iss
from mixjudge.inference import distance as D
from mixjudge.inference import evidence as E
from mixjudge.inference import menu_selection as M

PANEL = iss.issues()


def _similarities(values=None, clean=0.2):
    """A full 11-issue panel of similarities."""
    if values is None:
        values = {}
    return {issue: values.get(issue, clean) for issue in PANEL}


# ── evidence ────────────────────────────────────────────────────────────────

def test_evidence_is_the_clean_relative_difference():
    similarities = _similarities({"muddy": 0.5}, clean=0.1)
    evidence = E.issue_evidence(similarities, clean_similarity=0.3)
    assert evidence["muddy"] == pytest.approx(0.2)
    assert evidence["harsh"] == pytest.approx(-0.2)


def test_evidence_uses_the_full_panel_in_order():
    """The plan's third requirement: the submitted issue set and ordering."""
    evidence = E.issue_evidence(_similarities(), 0.0)
    assert list(evidence) == list(PANEL)
    assert len(evidence) == 11


def test_a_partial_panel_is_refused():
    """A mean over nine issues is not the paper's mean evidence."""
    partial = {issue: 0.1 for issue in PANEL[:9]}
    with pytest.raises(KeyError, match="needs all 11 issues"):
        E.issue_evidence(partial, 0.0)
    with pytest.raises(KeyError, match="Unexpected"):
        E.issue_evidence({**_similarities(), "stereo_width": 0.1}, 0.0)


def test_both_policies_minimize_and_mean_is_not_max():
    evidence = {issue: 0.0 for issue in PANEL}
    evidence["muddy"] = 1.1
    policies = E.evidence_policies(evidence)
    assert policies["max"] == pytest.approx(1.1)
    assert policies["mean"] == pytest.approx(1.1 / 11)
    assert policies["mean"] < policies["max"]


def test_aggregate_rejects_an_unknown_policy():
    evidence = E.issue_evidence(_similarities(), 0.0)
    with pytest.raises(KeyError, match="not a selection policy"):
        E.aggregate(evidence, policy="median")
    assert E.POLICIES == ("mean", "max")


def test_evidence_shifts_by_minus_the_clean_similarity():
    """A clip's own baseline cancels — that is the point of subtracting."""
    similarities = _similarities({"thin": 0.6})
    low = E.issue_evidence(similarities, 0.0)
    high = E.issue_evidence({k: v + 0.5 for k, v in similarities.items()}, 0.5)
    for issue in PANEL:
        assert low[issue] == pytest.approx(high[issue])


def test_evidence_object_reports_its_strongest_issue():
    similarities = _similarities({"harsh": 0.9})
    evidence = E.evidence_for(similarities, clean_similarity=0.1)
    assert evidence.strongest_issue == "harsh"
    assert evidence.max == pytest.approx(0.8)
    assert evidence.aggregate("max") == evidence.max
    assert evidence.aggregate("mean") == evidence.mean
    assert evidence.ranked()[0][0] == "harsh"
    assert len(evidence.ranked()) == 11


def test_evidence_is_not_a_probability():
    """Nothing bounds it to [0, 1], and the docs say so. Asserted so a future
    change that clamps it would be caught."""
    similarities = _similarities({"muddy": 0.95})
    evidence = E.issue_evidence(similarities, clean_similarity=-0.9)
    assert evidence["muddy"] > 1.0
    negative = E.issue_evidence(_similarities(clean=0.0), clean_similarity=0.5)
    assert all(v < 0 for v in negative.values())


def test_the_two_non_paper_aggregates_differ_from_the_paper_policies():
    """`mean`/`maxfault` are not `mean_margin`/`margin`.

    The research repository's own warning, asserted: quoting the wrong pair as
    a paper number is a real error that has happened.
    """
    similarities = _similarities({"muddy": 0.7})
    clean = 0.25
    all_four = E.all_aggregates(similarities, clean)
    assert all_four["mean_margin"] != all_four["mean"]
    assert all_four["margin"] != all_four["maxfault"]
    assert all_four["mean_margin"] == pytest.approx(all_four["mean"] - clean)
    assert all_four["margin"] == pytest.approx(all_four["maxfault"] - clean)


def test_a_missing_clean_reference_collapses_the_pairs():
    similarities = _similarities({"dull": 0.4})
    collapsed = E.all_aggregates(similarities, None)
    assert collapsed["margin"] == collapsed["maxfault"]
    assert collapsed["mean_margin"] == collapsed["mean"]


# ── the menu ────────────────────────────────────────────────────────────────

def test_the_menu_is_thirty_one_candidates():
    settings = M.candidate_settings()
    assert len(settings) == 31 == M.MENU_SIZE
    assert len([n for n in settings if "=" in n and "," not in n]) == 18
    assert len([n for n in settings if "," in n]) == 12
    assert M.NO_EDIT in settings


def test_no_edit_leaves_every_control_at_zero():
    assert all(v == 0.0 for v in M.candidate_settings()[M.NO_EDIT].values())


def test_every_candidate_declares_every_control():
    controls = {control for control, _ in M.CHAIN}
    for name, settings in M.candidate_settings().items():
        assert set(settings) == controls, name


def test_single_control_candidates_move_exactly_one_control():
    for name, settings in M.candidate_settings().items():
        if "=" not in name or "," in name:
            continue
        nonzero = [c for c, v in settings.items() if v != 0.0]
        assert len(nonzero) == 1, f"{name} moves {nonzero}"
        assert name == f"{nonzero[0]}={settings[nonzero[0]]}"


def test_two_control_candidates_move_exactly_two():
    for name, settings in M.candidate_settings().items():
        if "," not in name:
            continue
        nonzero = [c for c, v in settings.items() if v != 0.0]
        assert len(nonzero) == 2, f"{name} moves {nonzero}"
        assert tuple(sorted(nonzero)) in {tuple(sorted(c)) for c in M.COMBOS}


def test_the_menu_includes_wrong_direction_candidates():
    """Signed grids mean the menu is a genuine choice, not a severity dial."""
    settings = M.candidate_settings()
    assert "gain_db=-6.0" in settings
    assert "gain_db=6.0" in settings
    assert "lowshelf=-6.0" in settings


def test_no_edit_renders_to_the_input_unchanged(signals):
    vocal = signals.vocal_full()
    rendered = M.render_candidate(vocal, M.candidate_settings()[M.NO_EDIT],
                                   bell_hz=1000.0, sample_rate=signals.SR)
    assert np.array_equal(rendered, vocal)


def test_build_menu_renders_all_candidates_with_preserved_length(signals):
    vocal = signals.vocal_full()
    menu = M.build_menu(vocal, signals.SR)
    assert len(menu) == 31
    for name, audio in menu.items():
        assert len(audio) == len(vocal), name
        assert audio.dtype == np.float32, name
        assert np.all(np.isfinite(audio)), name


def test_build_menu_is_deterministic(signals):
    vocal = signals.vocal_full()
    first = M.build_menu(vocal, signals.SR)
    second = M.build_menu(vocal, signals.SR)
    for name in first:
        assert np.array_equal(first[name], second[name]), name


def test_build_menu_rejects_empty_audio():
    with pytest.raises(ValueError, match="empty vocal"):
        M.build_menu(np.zeros(0, dtype=np.float32))


# ── selection ───────────────────────────────────────────────────────────────

def test_selection_cannot_see_the_professional_version():
    """The load-bearing structural guarantee.

    `select` takes aggregates and nothing else — no audio, no target, no
    distances. The target is only reachable through `grade`, which runs after.
    Asserted on the signatures so a future parameter cannot quietly open a
    channel to the reference.
    """
    select_params = set(inspect.signature(M.select).parameters)
    assert select_params == {"aggregates", "policy"}

    aggregate_params = set(inspect.signature(M.aggregate_menu).parameters)
    assert aggregate_params == {"evidence_by_candidate", "policy"}

    # And a freshly selected Selection genuinely knows nothing.
    selection = M.select({"no_edit": 0.5, "gain_db=3.0": 0.2})
    assert selection.distances == {}
    assert selection.oracle is None
    with pytest.raises(KeyError):
        _ = selection.distance_of_pick


def test_selection_picks_the_lowest_aggregate():
    aggregates = {"no_edit": 0.5, "gain_db=3.0": 0.1, "bell=-6.0": 0.9}
    assert M.select(aggregates).pick == "gain_db=3.0"


def test_selection_is_independent_of_candidate_order():
    """The plan's sixth requirement."""
    base = {"no_edit": 0.5, "gain_db=3.0": 0.1, "bell=-6.0": 0.9,
            "comp=4.0": 0.3}
    forward = M.select(base)
    reversed_order = M.select(dict(reversed(list(base.items()))))
    assert forward.pick == reversed_order.pick
    assert forward.candidate_names == reversed_order.candidate_names


def test_ties_break_deterministically_by_name():
    tied = {"zebra": 0.1, "alpha": 0.1, "no_edit": 0.5}
    assert M.select(tied).pick == "alpha"
    assert M.select(dict(reversed(list(tied.items())))).pick == "alpha"


def test_selection_rejects_an_unknown_policy_and_an_empty_menu():
    with pytest.raises(KeyError, match="not a selection policy"):
        M.select({"no_edit": 0.1}, policy="median")
    with pytest.raises(ValueError, match="no candidates"):
        M.select({})


def test_duplicate_candidates_can_share_one_audio_buffer(signals):
    """The plan's fifth requirement.

    Two candidate names mapping to the same array must not interfere — nothing
    mutates the audio in place.
    """
    vocal = signals.vocal_full()
    shared = M.render_candidate(vocal, M.candidate_settings()["gain_db=3.0"],
                                 1000.0, signals.SR)
    before = shared.copy()
    menu = {"a": shared, "b": shared, M.NO_EDIT: vocal}
    professional = signals.vocal_reverberant()
    selection = M.select({"a": 0.2, "b": 0.2, M.NO_EDIT: 0.5})
    M.grade(selection, menu, professional, signals.SR)
    assert np.array_equal(shared, before), "grading mutated the audio"
    assert selection.distances["a"] == selection.distances["b"]


def test_grading_rejects_a_menu_that_does_not_match_the_selection(signals):
    selection = M.select({"no_edit": 0.5, "gain_db=3.0": 0.2})
    with pytest.raises(ValueError, match="disagree about which candidates"):
        M.grade(selection, {"no_edit": signals.vocal_full()},
                signals.vocal_reverberant(), signals.SR)


# ── grading arithmetic ──────────────────────────────────────────────────────

def _graded(pick_distance, no_edit_distance, oracle_distance, signals):
    """A Selection with hand-chosen distances, to check the arithmetic."""
    names = [M.NO_EDIT, "pick", "oracle"]
    selection = M.Selection(
        policy="mean", pick="pick",
        aggregates={M.NO_EDIT: 0.9, "pick": 0.1, "oracle": 0.5},
        candidate_names=names,
        distances={M.NO_EDIT: no_edit_distance, "pick": pick_distance,
                   "oracle": oracle_distance},
        oracle="oracle")
    return selection


def test_recovery_is_zero_for_no_improvement(signals):
    selection = _graded(pick_distance=10.0, no_edit_distance=10.0,
                        oracle_distance=5.0, signals=signals)
    assert selection.recovery == pytest.approx(0.0)
    assert not selection.closer


def test_recovery_is_one_at_the_oracle(signals):
    selection = _graded(pick_distance=5.0, no_edit_distance=10.0,
                        oracle_distance=5.0, signals=signals)
    assert selection.recovery == pytest.approx(1.0)
    assert selection.closer


def test_recovery_is_negative_when_moving_away(signals):
    selection = _graded(pick_distance=12.0, no_edit_distance=10.0,
                        oracle_distance=5.0, signals=signals)
    assert selection.recovery == pytest.approx(-0.4)
    assert not selection.closer


def test_recovery_is_nan_when_the_menu_offers_nothing(signals):
    """A denominator of zero is not a denominator."""
    selection = _graded(pick_distance=10.0, no_edit_distance=10.0,
                        oracle_distance=10.0, signals=signals)
    assert np.isnan(selection.recovery)


def test_oracle_rank_reads_from_the_policys_own_ordering(signals):
    selection = _graded(pick_distance=6.0, no_edit_distance=10.0,
                        oracle_distance=5.0, signals=signals)
    # aggregates: pick 0.1 < oracle 0.5 < no_edit 0.9, so the oracle is 2nd.
    assert selection.oracle_rank == 2


def test_summarize_reports_the_median_as_the_headline(signals):
    selections = [
        _graded(6.0, 10.0, 5.0, signals),    # recovery 0.8
        _graded(10.0, 10.0, 5.0, signals),   # recovery 0.0
        _graded(300.0, 10.0, 9.9, signals),  # a small denominator: -2900
    ]
    summary = M.summarize(selections)
    assert summary["n_clips"] == 3
    assert summary["recovery_median"] == pytest.approx(0.0)
    # The raw mean is destroyed by the third clip; the winsorized one is not.
    assert summary["recovery_mean_raw"] < -900
    assert -2.0 <= summary["recovery_mean_winsorized"] <= 1.0
    assert summary["recovery_denominator"] == "D_no_edit - D_oracle"


def test_summarize_reports_chance_for_oracle_rank():
    selection = M.Selection(
        policy="mean", pick="a", aggregates={"a": 0.1, "b": 0.2},
        candidate_names=["a", "b"],
        distances={"a": 1.0, "b": 2.0, M.NO_EDIT: 3.0}, oracle="a")
    selection.candidate_names = ["a", "b"]
    summary = M.summarize([selection])
    assert summary["oracle_rank_chance"] == 16.0


def test_summarize_rejects_an_empty_list():
    with pytest.raises(ValueError, match="no selections"):
        M.summarize([])


# ── the distance metric ─────────────────────────────────────────────────────

def test_distance_is_zero_for_identical_audio(signals):
    vocal = signals.vocal_full()
    assert D.acoustic_distance(vocal, vocal, signals.SR) == 0.0


def test_distance_is_symmetric_and_non_negative(signals):
    a, b = signals.vocal_full(), signals.vocal_dark()
    forward = D.acoustic_distance(a, b, signals.SR)
    backward = D.acoustic_distance(b, a, signals.SR)
    assert forward == pytest.approx(backward)
    assert forward > 0


def test_distance_detects_a_level_change(signals):
    vocal = signals.vocal_full()
    louder = (vocal * 2.0).astype(np.float32)
    # 6 dB of level, and the band energies all move by 6 dB too.
    assert D.acoustic_distance(louder, vocal, signals.SR) == \
        pytest.approx(6.02 + 6.02, abs=0.1)


def test_distance_detects_a_spectral_change_at_matched_level(signals):
    """A band-only change still registers, which is why bands are in it."""
    from mixjudge.curriculum.dsp import shelf_eq
    vocal = signals.vocal_full()
    darkened = shelf_eq(vocal, signals.SR, 8000, -12.0, kind="high")
    assert D.acoustic_distance(darkened, vocal, signals.SR) > 0.5


def test_distance_uses_the_overlap_of_unequal_inputs(signals):
    vocal = signals.vocal_full()
    assert D.acoustic_distance(vocal, vocal[:1000], signals.SR) == 0.0


def test_distance_rejects_zero_samples():
    with pytest.raises(ValueError, match="zero samples"):
        D.acoustic_distance(np.zeros(0, dtype=np.float32),
                            np.zeros(0, dtype=np.float32))


def test_band_differences_cover_every_band_plus_level(signals):
    diffs = D.band_differences(signals.vocal_full(), signals.vocal_dark(),
                               signals.SR)
    assert len(diffs) == len(D.OCTAVE_BANDS) + 1
    assert "level" in diffs
    assert "62-125Hz" in diffs
    assert "8000-16000Hz" in diffs

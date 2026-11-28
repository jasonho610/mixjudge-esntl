"""Phase 7 equivalence: evidence, the menu, and the distance metric.

None of this needs a checkpoint: the evidence arithmetic takes similarities as
input, and the menu and the distance metric are pure signal processing. The
golden was still produced by running the research implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from mixjudge.inference import distance as D
from mixjudge.inference import evidence as E
from mixjudge.inference import menu_selection as M
from tests.conftest import dsp_versions_match

pytestmark = pytest.mark.equivalence

TOL = 1e-9


# ── the evidence policies ───────────────────────────────────────────────────

def test_anchor_panel_order_matches_the_source(golden_inference):
    from mixjudge.curriculum import issues as iss
    assert list(iss.issues()) == golden_inference["anchor_names"]


def test_all_four_aggregates_match_the_source(golden_inference):
    """Including the two the paper does not report, so a reader meeting them
    elsewhere can reproduce them."""
    for name, want in golden_inference["evidence_candidates"].items():
        similarities = want["per_issue_similarity"]
        clean = want["clean_similarity"]
        got = E.all_aggregates(similarities, clean)
        for key, expected in want["all_criteria"].items():
            assert got[key] == pytest.approx(expected, abs=TOL), \
                f"{name} {key}"


def test_the_papers_policies_are_the_clean_relative_pair(golden_inference):
    """mean evidence is `mean_margin`; maximum evidence is `margin`."""
    for name, want in golden_inference["evidence_candidates"].items():
        similarities = want["per_issue_similarity"]
        clean = want["clean_similarity"]
        evidence = E.issue_evidence(similarities, clean)
        policies = E.evidence_policies(evidence)
        assert policies["mean"] == pytest.approx(
            want["all_criteria"]["mean_margin"], abs=TOL), name
        assert policies["max"] == pytest.approx(
            want["all_criteria"]["margin"], abs=TOL), name
    assert E.RESEARCH_KEYS == {"mean": "mean_margin", "max": "margin"}


def test_the_non_clean_relative_aggregates_match_the_source(golden_inference):
    for name, want in golden_inference["evidence_candidates"].items():
        raw = E.aggregate_without_clean_reference(
            want["per_issue_similarity"])
        assert raw["mean"] == pytest.approx(want["all_criteria"]["mean"],
                                            abs=TOL), name
        assert raw["maxfault"] == pytest.approx(
            want["all_criteria"]["maxfault"], abs=TOL), name


def test_a_missing_clean_reference_collapses_as_the_source_does(
        golden_inference):
    for name, want in golden_inference["evidence_candidates"].items():
        got = E.all_aggregates(want["per_issue_similarity"], None)
        for key, expected in want["all_criteria_no_clean"].items():
            assert got[key] == pytest.approx(expected, abs=TOL), \
                f"{name} {key}"


# ── the menu ────────────────────────────────────────────────────────────────

def test_the_chain_and_combos_match_the_source(golden_inference):
    menu = golden_inference["menu"]
    assert [[k, list(v)] for k, v in M.CHAIN] == menu["chain"]
    assert [list(c) for c in M.COMBOS] == menu["combos"]


def test_the_menu_is_exactly_the_papers_thirty_one(golden_inference):
    """1 no-edit + 18 single-control + 12 two-control."""
    menu = golden_inference["menu"]
    settings = M.candidate_settings()
    assert len(settings) == M.MENU_SIZE == menu["n_candidates"] == 31
    assert sorted(settings) == menu["candidate_names"]

    singles = [n for n in settings if "=" in n and "," not in n]
    combos = [n for n in settings if "," in n]
    assert len(singles) == 18
    assert len(combos) == 12
    assert M.NO_EDIT in settings


def test_the_bell_frequency_matches_the_source(golden_inference, signals):
    menu = golden_inference["menu"]
    vocal = signals.signal(menu["vocal"])
    assert M.bell_frequency(vocal, signals.SR) == pytest.approx(
        menu["bell_hz"], abs=TOL)


def test_rendered_candidates_are_bit_identical(golden_inference, signals):
    """Skipped, loudly, when the DSP stack differs from the freeze."""
    matched, detail = dsp_versions_match("inference")
    if not matched:
        pytest.skip(f"DSP versions differ from the freeze ({detail}); the "
                    f"distance comparison below still applies")

    menu = golden_inference["menu"]
    vocal = signals.signal(menu["vocal"])
    rendered = M.build_menu(vocal, signals.SR, bell_hz=menu["bell_hz"])
    mismatches = [name for name, audio in rendered.items()
                  if signals.sha256(audio) != menu["candidate_sha256"][name]]
    assert not mismatches, (
        f"{len(mismatches)} candidate(s) differ from the source: "
        f"{mismatches[:5]}")


def test_candidate_distances_match_the_source(golden_inference, signals):
    """The quantity grading depends on, over all 31 candidates."""
    menu = golden_inference["menu"]
    vocal = signals.signal(menu["vocal"])
    professional = signals.signal(menu["professional"])
    rendered = M.build_menu(vocal, signals.SR, bell_hz=menu["bell_hz"])

    worst = 0.0
    for name, audio in rendered.items():
        got = D.acoustic_distance(audio, professional, signals.SR)
        want = menu["distances"][name]
        worst = max(worst, abs(got - want))
        assert got == pytest.approx(want, abs=1e-6), name
    assert worst < 1e-6


# ── the distance metric ─────────────────────────────────────────────────────

def test_the_octave_bands_match_the_source(golden_inference):
    assert [list(b) for b in D.OCTAVE_BANDS] == \
        golden_inference["distance"]["bands"]
    assert len(D.OCTAVE_BANDS) == 8
    assert D.OCTAVE_BANDS[0][0] == 62
    assert D.OCTAVE_BANDS[-1][1] == 16000


def test_distance_pairs_match_the_source(golden_inference, signals):
    want = golden_inference["distance"]
    for pair, expected in want["pairs"].items():
        a, b = pair.split("__")
        got = D.acoustic_distance(signals.signal(a), signals.signal(b),
                                  signals.SR)
        assert got == pytest.approx(expected, abs=TOL), pair


def test_self_distance_is_zero(golden_inference, signals):
    assert golden_inference["distance"]["self_distance"] == 0.0
    vocal = signals.vocal_full()
    assert D.acoustic_distance(vocal, vocal, signals.SR) == 0.0


# ── the selection-exclusion note ────────────────────────────────────────────

def test_the_excluded_dims_are_recorded_but_not_applied(golden_inference):
    """The research implementation has a restricted panel that drops `too_wet`
    and `over_compressed`. The paper's reported policies do not use it, so this
    package does not implement it — asserted so the omission is deliberate.
    """
    assert golden_inference["selection_exclude_dims"] == [
        "over_compressed", "too_wet"]
    assert not hasattr(M, "SELECTION_EXCLUDE_DIMS")
    assert not hasattr(E, "SELECTION_EXCLUDE_DIMS")


def test_the_research_criteria_names_are_all_covered(golden_inference):
    assert sorted(golden_inference["criteria"]) == sorted(
        E.all_aggregates({i: 0.0 for i in
                          __import__("mixjudge.curriculum.issues",
                                     fromlist=["issues"]).issues()}, 0.0))


def test_recovery_clip_matches_the_source(golden_inference):
    assert list(M.RECOVERY_CLIP) == golden_inference["recovery_clip"]


# ── end to end, with the released checkpoint ────────────────────────────────

@pytest.mark.needs_checkpoint
class TestEndToEndSelection:
    """The whole path: render 31 candidates, score them, pick, then grade.

    This is Phase 7's gate — the public implementation must choose the same
    candidate as the research implementation.

    **It pins the path, not the quality.** On these synthetic fixtures the
    model does badly: every policy picks a candidate further from the stand-in
    professional version than no edit, and the true-closest candidate lands
    around rank 30 of 31. That is what an out-of-distribution input looks like,
    and the paper's R_med of .665 is measured on real vocals. Nothing here is
    evidence about the model's judgment.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def scored(golden_selection, mixjudge_model, signals):
        """Render and score the whole menu once for this class."""
        from mixjudge.curriculum import issues as iss

        vocal = signals.signal(golden_selection["vocal"])
        backing = signals.signal(golden_selection["backing"])
        menu = M.build_menu(vocal, signals.SR,
                            bell_hz=golden_selection["bell_hz"])
        clean_anchor = mixjudge_model.embed_text([iss.clean_anchor()])[0]

        per_issue, clean, evidence = {}, {}, {}
        for name, audio in menu.items():
            similarities = mixjudge_model.score_issues(audio, backing)
            state = mixjudge_model.embed_state(audio, backing)
            clean_similarity = float(clean_anchor @ state)
            per_issue[name] = similarities
            clean[name] = clean_similarity
            evidence[name] = E.issue_evidence(similarities, clean_similarity)
        return menu, per_issue, clean, evidence

    def test_the_checkpoint_is_the_one_the_golden_used(self, checkpoints,
                                                       golden_selection):
        from mixjudge.model.checkpoint import sha256_file
        clap, model = checkpoints
        assert sha256_file(model) == golden_selection["checkpoint_sha256"]
        assert sha256_file(clap) == golden_selection["clap_backbone_sha256"]

    def test_candidate_similarities_match_the_source(self, scored,
                                                     golden_selection):
        _menu, per_issue, _clean, _evidence = scored
        worst = 0.0
        for name, want in golden_selection["per_issue_similarity"].items():
            for issue, expected in want.items():
                worst = max(worst, abs(per_issue[name][issue] - expected))
        assert worst < 5e-06, f"worst similarity difference {worst:.3e}"

    def test_aggregates_match_the_source(self, scored, golden_selection):
        _menu, per_issue, clean, _evidence = scored
        for name, want in golden_selection["aggregates"].items():
            got = E.all_aggregates(per_issue[name], clean[name])
            for key, expected in want.items():
                assert got[key] == pytest.approx(expected, abs=5e-06), \
                    f"{name} {key}"

    def test_the_same_candidate_is_chosen(self, scored, golden_selection):
        """Phase 7's gate, for both policies the paper reports."""
        _menu, _per_issue, _clean, evidence = scored
        for policy, research_key in E.RESEARCH_KEYS.items():
            aggregates = M.aggregate_menu(evidence, policy=policy)
            selection = M.select(aggregates, policy=policy)
            expected = golden_selection["picks"][research_key]["pick"]
            assert selection.pick == expected, (
                f"{policy} evidence chose {selection.pick}, the source chose "
                f"{expected}")

    def test_candidate_ordering_matches_the_source(self, scored,
                                                   golden_selection):
        """Not only the pick — the whole ordering, which rho_menu depends on."""
        _menu, _per_issue, _clean, evidence = scored
        for policy, research_key in E.RESEARCH_KEYS.items():
            aggregates = M.aggregate_menu(evidence, policy=policy)
            ours = sorted(aggregates, key=lambda n: (aggregates[n], n))
            source = {n: v[research_key]
                      for n, v in golden_selection["aggregates"].items()}
            theirs = sorted(source, key=lambda n: (source[n], n))
            for position, (a, b) in enumerate(zip(ours, theirs)):
                if a != b:
                    assert abs(source[a] - source[b]) < 5e-06, (
                        f"{policy}: rank {position} is {a} here and {b} in "
                        f"the source, {abs(source[a] - source[b]):.3e} apart")

    def test_grading_matches_the_source(self, scored, golden_selection,
                                        signals):
        menu, _per_issue, _clean, evidence = scored
        professional = signals.signal(golden_selection["professional"])
        for policy, research_key in E.RESEARCH_KEYS.items():
            aggregates = M.aggregate_menu(evidence, policy=policy)
            selection = M.grade(M.select(aggregates, policy=policy), menu,
                                professional, signals.SR)
            want = golden_selection["picks"][research_key]
            assert selection.oracle == golden_selection["oracle"]
            assert selection.distance_of_pick == pytest.approx(
                want["distance_of_pick"], abs=1e-6)
            assert selection.closer == want["closer"]
            assert selection.recovery == pytest.approx(want["recovery"],
                                                       abs=1e-6)
            assert selection.oracle_rank == want["oracle_rank"]
            assert selection.distance_of_no_edit == pytest.approx(
                golden_selection["distance_of_no_edit"], abs=1e-6)

"""Phase 3 equivalence: all 18 recipes, against the frozen source outputs.

Each of the 111 golden cases is replayed through the public `apply_recipe` and
compared on three levels, strongest first:

1. **the decision and its reason** — exact, always. These are discrete and they
   decide whether a state enters the corpus.
2. **the rendered samples** — SHA-256, when numpy, scipy, and pedalboard match
   the versions the golden was frozen with. pedalboard's filters and limiter are
   not documented as bit-stable across releases, so this check is skipped with
   an explicit message rather than silently weakened when they differ.
3. **the acoustic measurements** — within tolerance, always. This is what
   carries the comparison when the hashes cannot.
"""

from __future__ import annotations

import numpy as np
import pytest

from mixjudge.curriculum import recipes as R
from tests.conftest import dsp_versions_match

pytestmark = pytest.mark.equivalence

#: Tolerance for the acoustic measurements when sample hashes are unavailable.
#: dB-domain quantities over a 4-second fixture; a real behavioural change moves
#: these by whole dB, while a filter-implementation difference stays far below.
MEASUREMENT_ATOL_DB = 0.05


def _inputs(case: dict, signals):
    """Rebuild one golden case's inputs from the fixture generators."""
    vocal = signals.signal(case["vocal"])
    kwargs = dict(case["kwargs"])

    if case["recipe"] == "masking_static":
        stem_set = kwargs.pop("stems")
        if stem_set == "incoherent_single":
            stems = {"wide": signals.signal("backing_incoherent")}
        else:
            stems = signals.stem_set(stem_set)
        backing = (signals.sum_stems(stems) if stems
                   else signals.signal("backing_full"))
        return vocal, backing, {"stems": stems, **kwargs}

    if case["recipe"] == "too_dry_dereverb":
        dry = signals.signal(kwargs.pop("dry_signal"))
        return vocal, signals.signal(case["backing"]), {"dry_vocal": dry,
                                                        **kwargs}

    return vocal, signals.signal(case["backing"]), kwargs


def _replay(case: dict, signals) -> R.RecipeResult:
    vocal, backing, kwargs = _inputs(case, signals)
    return R.apply_recipe(
        issue=case["dimension"], recipe=case["recipe"],
        severity=case["severity"], vocal=vocal, backing=backing,
        sample_rate=signals.SR, **kwargs)


def _case_id(case: dict) -> str:
    return f"{case['recipe']}/{case['case']}/{case['severity']}"


# ── the roster ──────────────────────────────────────────────────────────────

def test_registry_matches_source(golden_recipes):
    assert {i: sorted(r) for i, r in R.REGISTRY.items()} == \
        golden_recipes["registry"]
    assert list(R.REGISTRY) == golden_recipes["dimensions"]
    assert len(R.all_recipes()) == golden_recipes["n_recipes"] == 18


def test_fixture_signals_still_hash_as_frozen(golden_recipes, signals):
    """If the fixtures drifted, every comparison below would be meaningless."""
    assert signals.fixture_hashes() == golden_recipes["fixture_sha256"]


def test_stem_sets_still_hash_as_frozen(golden_recipes, signals):
    for name, stems in golden_recipes["stem_sets"].items():
        actual = {k: signals.sha256(v)
                  for k, v in signals.stem_set(name).items()}
        assert actual == stems, name


# ── the decision ────────────────────────────────────────────────────────────

def test_every_case_reaches_the_same_decision(golden_recipes, signals):
    """The accept/reject verdict and its reason string, exactly."""
    mismatches = []
    for case in golden_recipes["cases"]:
        result = _replay(case, signals)
        if result.eligible != case["ok"] or result.reason != case["reason"]:
            mismatches.append(
                f"{_case_id(case)}:\n"
                f"    expected eligible={case['ok']} {case['reason']!r}\n"
                f"    actual   eligible={result.eligible} {result.reason!r}")
    assert not mismatches, (
        f"{len(mismatches)} of {len(golden_recipes['cases'])} cases diverged "
        f"from the source:\n" + "\n".join(mismatches))


def test_output_lengths_are_preserved(golden_recipes, signals):
    for case in golden_recipes["cases"]:
        result = _replay(case, signals)
        assert len(result.vocal) == case["n_samples_fig"], _case_id(case)
        assert len(result.backing) == case["n_samples_bed"], _case_id(case)


# ── the samples ─────────────────────────────────────────────────────────────

def test_rendered_audio_is_bit_identical(golden_recipes, signals):
    """SHA-256 over the rendered float32 — the strongest available check.

    Skipped, loudly, when the DSP stack differs from the freeze.
    """
    matched, detail = dsp_versions_match("recipes")
    if not matched:
        pytest.skip(f"DSP versions differ from the freeze, so sample hashes "
                    f"are not comparable ({detail}); the decision and "
                    f"measurement checks still apply")

    mismatches = []
    for case in golden_recipes["cases"]:
        result = _replay(case, signals)
        if signals.sha256(result.vocal) != case["fig_sha256"]:
            mismatches.append(f"{_case_id(case)}: vocal")
        if signals.sha256(result.backing) != case["bed_sha256"]:
            mismatches.append(f"{_case_id(case)}: backing")
    assert not mismatches, (
        f"{len(mismatches)} rendered signals differ from the source "
        f"({detail}):\n  " + "\n  ".join(mismatches))


# ── the measurements ────────────────────────────────────────────────────────

def test_acoustic_measurements_match(golden_recipes, signals):
    """Every measurement, on every case, within tolerance.

    This is the check that survives a DSP version change, so it is the one that
    must never be relaxed.
    """
    mismatches = []
    for case in golden_recipes["cases"]:
        result = _replay(case, signals)
        expected = case["measurements"]
        assert set(result.measurements) == {
            k.replace("fig_", "vocal_").replace("bed_", "backing_")
            for k in expected}, _case_id(case)
        for key, want in expected.items():
            got = result.measurements[
                key.replace("fig_", "vocal_").replace("bed_", "backing_")]
            if not np.isclose(got, want, atol=MEASUREMENT_ATOL_DB, rtol=0):
                mismatches.append(
                    f"{_case_id(case)} {key}: expected {want:.6f}, "
                    f"got {got:.6f}")
    assert not mismatches, (
        f"{len(mismatches)} measurements diverged:\n  "
        + "\n  ".join(mismatches[:30]))


# ── coverage the contract promises ──────────────────────────────────────────

def test_every_recipe_has_an_accepting_case(golden_recipes, signals, contract):
    accepting = set()
    for case in golden_recipes["cases"]:
        if _replay(case, signals).eligible:
            accepting.add(case["recipe"])
    assert accepting == set(R.all_recipes()), (
        f"no accepting case reproduced for "
        f"{sorted(set(R.all_recipes()) - accepting)}")
    assert accepting == set(contract["coverage"]["recipes_with_accepting_case"])


def test_rejecting_coverage_matches_the_declared_gaps(golden_recipes, signals,
                                                      contract):
    """Three recipes have no rejecting branch in the source at all.

    `too_wet_quantity`, `too_wet_timing`, and `too_dry_band_contrast` return
    `ok=True` on every path. That is a property of the submitted curriculum, so
    it is asserted here rather than worked around — if one of them ever starts
    rejecting, this test says so.
    """
    rejecting = set()
    for case in golden_recipes["cases"]:
        if not _replay(case, signals).eligible:
            rejecting.add(case["recipe"])
    assert rejecting == set(contract["coverage"]["recipes_with_rejecting_case"])

    declared = {u for gap in contract["declared_gaps"]
                for u in gap["unsatisfied_for"]}
    for recipe in set(R.all_recipes()) - rejecting:
        assert recipe in declared, (
            f"{recipe} has no rejecting case and no declared gap explaining it")

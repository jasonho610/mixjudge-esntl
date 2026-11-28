"""Phase 3 properties: what must hold of every recipe, not just the frozen cases.

The equivalence suite proves this package renders what the research
implementation renders. These tests assert the curriculum's structural claims —
ordered ladders, preserved timing, the loudness policy, the safety gates, and
that each recipe's intended acoustic proxy actually moves the way its name says.
"""

from __future__ import annotations

import numpy as np
import pytest

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum import measurements as m
from mixjudge.curriculum import recipes as R
from mixjudge.curriculum import validation as V

SR = 44_100


@pytest.fixture(scope="module")
def vocal(signals):
    return signals.vocal_full()


@pytest.fixture(scope="module")
def backing(signals):
    return signals.backing_full()


def _render(recipe, severity, signals, **kwargs):
    """Apply one recipe on whichever fixtures reach its accepting branch."""
    issue = R.issue_of(recipe)
    if recipe == "masking_static":
        stems = signals.masking_stems()
        return R.apply_recipe(issue, recipe, severity,
                              signals.vocal_full(), signals.sum_stems(stems),
                              SR, stems=stems, **kwargs)
    if recipe == "too_dry_dereverb":
        return R.apply_recipe(issue, recipe, severity,
                              signals.vocal_reverberant(),
                              signals.backing_full(), SR,
                              dry_vocal=signals.vocal_full(), **kwargs)
    if recipe == "muddy_clash":
        return R.apply_recipe(issue, recipe, severity, signals.vocal_full(),
                              signals.backing_lowmid(), SR, **kwargs)
    if recipe == "thin_body_deficit":
        return R.apply_recipe(issue, recipe, severity, signals.vocal_mid_body(),
                              signals.backing_full(), SR, **kwargs)
    if recipe.startswith("over_compressed"):
        return R.apply_recipe(issue, recipe, severity, signals.vocal_dynamic(),
                              signals.backing_full(), SR, **kwargs)
    return R.apply_recipe(issue, recipe, severity, signals.vocal_full(),
                          signals.backing_full(), SR, **kwargs)


# ── the roster ──────────────────────────────────────────────────────────────

def test_eleven_issues_eighteen_recipes():
    assert len(R.REGISTRY) == 11
    assert len(R.all_recipes()) == 18
    assert len(set(R.all_recipes())) == 18


def test_registry_covers_exactly_the_curriculum_issues():
    assert list(R.REGISTRY) == list(iss.issues())


def test_every_recipe_resolves_to_its_issue():
    for issue in iss.issues():
        for recipe in R.recipes_for(issue):
            assert R.issue_of(recipe) == issue


def test_unknown_names_are_rejected():
    with pytest.raises(KeyError, match="not a curriculum issue"):
        R.apply_recipe("mudy", "muddy_tone", "mild", np.zeros(100,
                       dtype=np.float32), np.zeros(100, dtype=np.float32))
    with pytest.raises(KeyError, match="does not realize"):
        R.apply_recipe("muddy", "dull_air", "mild", np.zeros(100,
                       dtype=np.float32), np.zeros(100, dtype=np.float32))
    with pytest.raises(KeyError, match="not a severity"):
        R.apply_recipe("muddy", "muddy_tone", "extreme",
                       np.zeros(100, dtype=np.float32),
                       np.zeros(100, dtype=np.float32))
    with pytest.raises(KeyError, match="not a curriculum recipe"):
        R.issue_of("make_it_pop")


# ── severity ordering ───────────────────────────────────────────────────────

def test_every_recipe_has_a_declared_severity_parameter():
    assert set(V.SEVERITY_PARAMETER) == set(R.all_recipes())


def test_every_severity_ladder_is_strictly_ordered():
    unordered = [r for r in R.all_recipes() if not V.severity_is_ordered(r)]
    assert not unordered, f"severity is not monotonic for {unordered}"


def test_parameters_are_declared_for_every_recipe_and_severity():
    for recipe in R.all_recipes():
        for severity in iss.severities():
            assert R.PARAMETERS[recipe][severity], f"{recipe}/{severity}"


def test_too_wet_timing_degrades_by_worse_management_not_more_reverb():
    """Its severity is carried by *less* ducking, which is easy to misread."""
    ladder = V.severity_ladder("too_wet_timing")
    assert ladder == [0.8, 0.45, 0.15]
    for severity in iss.severities():
        assert R.PARAMETERS["too_wet_timing"][severity]["decay_s"] == 1.0


# ── shape, timing, and dtype ────────────────────────────────────────────────

def test_length_and_sample_rate_are_preserved(signals):
    n = signals.N
    for recipe in R.all_recipes():
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            assert len(result.vocal) == n, f"{recipe}/{severity} vocal"
            assert len(result.backing) == n, f"{recipe}/{severity} backing"
            assert result.vocal.dtype == np.float32
            assert result.backing.dtype == np.float32


def test_output_is_finite_for_every_recipe(signals):
    for recipe in R.all_recipes():
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            assert np.all(np.isfinite(result.vocal)), f"{recipe}/{severity}"
            assert np.all(np.isfinite(result.backing)), f"{recipe}/{severity}"


def test_empty_audio_is_rejected_with_a_clear_error():
    empty = np.zeros(0, dtype=np.float32)
    ok = np.zeros(1000, dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        R.apply_recipe("muddy", "muddy_tone", "mild", empty, ok)
    with pytest.raises(ValueError, match="non-empty"):
        R.apply_recipe("muddy", "muddy_tone", "mild", ok, empty)


def test_non_finite_output_is_refused_even_if_the_recipe_accepted(monkeypatch,
                                                                  signals):
    """`apply_recipe` is the backstop, whatever a recipe concludes."""
    def poisoned(vocal, backing, sr, severity, **kwargs):
        out = vocal.copy()
        out[0] = np.nan
        return out, backing, True, "recipe thought this was fine"

    monkeypatch.setitem(R.REGISTRY["dull"], "dull_air", poisoned)
    result = R.apply_recipe("dull", "dull_air", "mild", signals.vocal_full(),
                            signals.backing_full(), SR)
    assert not result.eligible
    assert result.reason == "output contains NaN or Inf"


# ── the loudness policy ─────────────────────────────────────────────────────

#: Recipes whose loudness trim is **one-sided**: they pull down if compression
#: plus makeup left the result louder, but never boost back up, because that
#: would inflate the crest factor in the wrong direction. So their output may
#: legitimately end up quieter than the input.
ONE_SIDED_TRIM = {"over_compressed", "over_compressed_parallel"}


def test_loudness_trimming_recipes_hold_the_vocals_loudness(signals):
    """Most non-level recipes normalize, so the issue is not confounded by level.

    The tolerance is wide on purpose: `loudness_trim` computes the exact gain
    and then `peak_limit` may clamp it, so the match can legitimately miss.
    That behaviour is documented in `measurements.loudness_trim`.

    The reference is each recipe's *own* input rather than one fixed signal,
    because several recipes are rendered from a different fixture to reach
    their accepting branch.
    """
    for recipe in R.all_recipes():
        if recipe in R.NO_LOUDNESS_TRIM:
            continue
        source_vocal, _ = _proxy_inputs(recipe, signals)
        reference = m.loudness_lufs(source_vocal, SR)
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            if not result.eligible:
                continue
            after = m.loudness_lufs(result.vocal, SR)
            if recipe in ONE_SIDED_TRIM:
                assert after <= reference + 1.5, (
                    f"{recipe}/{severity} came out {after - reference:+.2f} LU "
                    f"louder despite a one-sided trim")
            else:
                assert abs(after - reference) < 1.5, (
                    f"{recipe}/{severity} moved loudness "
                    f"{after - reference:+.2f} LU despite trimming")


def test_level_recipes_deliberately_change_loudness(signals):
    """`too_loud` and `too_quiet` must move level — it is the fault."""
    reference = m.loudness_lufs(signals.vocal_full(), SR)
    loud = _render("too_loud_level", "medium", signals)
    assert m.loudness_lufs(loud.vocal, SR) > reference + 3
    quiet = _render("too_quiet_level", "severe", signals)
    assert m.loudness_lufs(quiet.vocal, SR) < reference - 3


def test_the_no_trim_list_is_exactly_the_documented_exceptions():
    assert set(R.NO_LOUDNESS_TRIM) == {
        "too_loud_level", "too_loud_level_clipped", "too_quiet_level",
        "harsh_sibilance", "too_dry_band_contrast"}
    for recipe, reason in R.NO_LOUDNESS_TRIM.items():
        assert reason, f"{recipe} is exempt with no reason given"


def test_only_too_dry_band_contrast_edits_the_backing(signals):
    """Every other recipe leaves the backing untouched, or rebuilds it from
    stems in masking's case."""
    original = signals.backing_full()
    for recipe in R.all_recipes():
        if recipe in ("too_dry_band_contrast", "masking_static"):
            continue
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            if recipe in ("muddy_clash", "thin_body_deficit"):
                continue  # rendered against a different backing fixture
            assert np.array_equal(result.backing, original), \
                f"{recipe}/{severity} modified the backing"

    wet = _render("too_dry_band_contrast", "severe", signals)
    assert not np.array_equal(wet.backing, original)
    assert np.array_equal(wet.vocal, signals.vocal_full())


# ── clipping ────────────────────────────────────────────────────────────────

def test_unexpected_clipping_is_rejected(signals):
    """Every accepted state is clip-clean, except the recipe built to clip."""
    for recipe in R.all_recipes():
        if recipe in V.DELIBERATE_CLIPPING:
            continue
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            if not result.eligible:
                continue
            clipping = [p for p in V.state_problems(result, SR)
                        if p.kind == "clipping"]
            assert not clipping, f"{recipe}/{severity}: {clipping}"


def test_the_deliberate_clipping_recipe_has_its_own_rule(signals):
    """`too_loud_level_clipped` inverts the gate: it accepts only a genuinely
    clipped push, and refuses one so destroyed it reads as broken."""
    clean = _render("too_loud_level_clipped", "mild", signals)
    assert not clean.eligible
    assert "no clipping to demonstrate" in clean.reason

    clipped = _render("too_loud_level_clipped", "severe", signals)
    assert clipped.eligible
    assert m.clip_fraction(clipped.vocal) > 0
    assert m.clip_fraction(clipped.vocal) <= R.TOO_LOUD_DESTROYED_FRAC

    # And its sibling over the same ladder refuses exactly the case it accepts.
    sibling = _render("too_loud_level", "severe", signals)
    assert not sibling.eligible
    assert "clipping" in sibling.reason


def test_destroyed_clipping_is_refused(signals):
    """A hot input pushes the clipped fraction past the destroyed threshold."""
    hot = (signals.vocal_full() * 3.0).astype(np.float32)
    result = R.apply_recipe("too_loud", "too_loud_level_clipped", "severe",
                            hot, signals.backing_full(), SR)
    assert not result.eligible
    assert "too destroyed" in result.reason


# ── the intended acoustic proxy ─────────────────────────────────────────────

def _band_relative(audio, lo, hi):
    """A band's level relative to the signal's own overall level.

    Relative, not absolute, so a loudness trim cannot mask the change the
    recipe made.
    """
    return m.band_energy_db(audio, SR, lo, hi) - m.rms_db(audio)


def _gap_energy_db(audio):
    """Energy in the quiet gaps between phrases, relative to overall level.

    The probe for reverberation. `reverb_tail_ratio_db` measures the last 30%
    of a signal, which describes a clip's structure rather than its
    reverberance and barely moves on a 4-second fixture with repeating
    phrases. What reverb actually does is fill the gaps, so that is what this
    measures.
    """
    envelope = np.abs(audio).astype(np.float64)
    win = int(0.02 * SR)
    smoothed = np.convolve(envelope, np.ones(win) / win, mode="same")
    gaps = audio[smoothed < np.percentile(smoothed, 35)]
    return m.rms_db(gaps) - m.rms_db(audio)


def _applied_gain_spread_db(before, after):
    """Standard deviation of the gain a recipe applied, in dB.

    The probe for `under_compressed_fader`, whose fault is a *time-varying*
    gain. A frame-level level spread does not see it: the loudness trim
    renormalizes the whole clip, and frames straddling a phrase boundary
    dominate the statistic. Measuring the gain itself isolates exactly the
    wobble the recipe introduces, since a constant trim adds no variance.
    """
    n = min(len(before), len(after))
    before, after = before[:n], after[:n]
    loud = np.abs(before) > np.percentile(np.abs(before), 70)
    ratio = np.abs(after[loud]) / (np.abs(before[loud]) + 1e-12)
    return float(np.std(20 * np.log10(ratio + 1e-12)))


def _masking_band(signals):
    """The 1/3-octave band around the fixture vocal's measured presence peak."""
    f_peak = m.prominent_band(signals.vocal_full(), SR, 500, 5000)
    return f_peak / 2 ** (1 / 6), f_peak * 2 ** (1 / 6)


#: (recipe, severity, probe, expected direction). The probe reads the quantity
#: the recipe's name claims to change. Severity is per recipe because a few
#: reject at severe by design — `too_loud_level` clips there, which is exactly
#: what its clipped sibling exists to accept.
PROXIES = [
    ("too_loud_level", "medium", lambda a, b, s: m.rms_db(a), +1),
    ("too_quiet_level", "severe", lambda a, b, s: m.rms_db(a), -1),
    ("muddy_tone", "severe",
     lambda a, b, s: _band_relative(a, 150, 600), +1),
    ("muddy_clash", "severe",
     lambda a, b, s: _band_relative(a, 200, 500), +1),
    ("thin_presence_tilt", "severe",
     lambda a, b, s: (_band_relative(a, 2000, 3500)
                      - _band_relative(a, 100, 400)), +1),
    ("thin_body_deficit", "severe",
     lambda a, b, s: _band_relative(a, 100, 300), -1),
    ("harsh_sibilance", "severe",
     lambda a, b, s: _band_relative(a, 4000, 10000), +1),
    ("dull_air", "severe",
     lambda a, b, s: _band_relative(a, 10000, 16000), -1),
    ("too_wet_quantity", "severe", lambda a, b, s: _gap_energy_db(a), +1),
    ("too_wet_timing", "severe", lambda a, b, s: _gap_energy_db(a), +1),
    ("too_dry_dereverb", "severe", lambda a, b, s: _gap_energy_db(a), -1),
    ("too_dry_band_contrast", "severe",
     lambda a, b, s: _gap_energy_db(b), +1),
    ("over_compressed", "severe", lambda a, b, s: m.crest_factor_db(a), -1),
    ("over_compressed_parallel", "severe",
     lambda a, b, s: m.crest_factor_db(a), -1),
    ("masking_static", "severe",
     lambda a, b, s: _band_relative(b, *_masking_band(s)), +1),
]


def _proxy_inputs(recipe, signals):
    """The same inputs `_render` uses, so a probe compares like with like."""
    if recipe == "masking_static":
        stems = signals.masking_stems()
        return signals.vocal_full(), signals.sum_stems(stems)
    if recipe == "too_dry_dereverb":
        return signals.vocal_reverberant(), signals.backing_full()
    if recipe == "muddy_clash":
        return signals.vocal_full(), signals.backing_lowmid()
    if recipe == "thin_body_deficit":
        return signals.vocal_mid_body(), signals.backing_full()
    if recipe.startswith("over_compressed"):
        return signals.vocal_dynamic(), signals.backing_full()
    return signals.vocal_full(), signals.backing_full()


@pytest.mark.parametrize("recipe,severity,probe,direction", PROXIES,
                         ids=[p[0] for p in PROXIES])
def test_intended_proxy_moves_in_the_expected_direction(recipe, severity,
                                                        probe, direction,
                                                        signals):
    result = _render(recipe, severity, signals)
    assert result.eligible, \
        f"{recipe}/{severity} did not accept: {result.reason}"

    before_v, before_b = _proxy_inputs(recipe, signals)
    before = probe(before_v, before_b, signals)
    after = probe(result.vocal, result.backing, signals)
    delta = after - before
    assert delta * direction > 0.1, (
        f"{recipe} moved its proxy by {delta:+.2f} dB, expected "
        f"{'an increase' if direction > 0 else 'a decrease'}")


def test_every_recipe_has_a_proxy_check():
    """No recipe gets to skip the question of whether it does what it says."""
    covered = {p[0] for p in PROXIES} | {
        "too_loud_level_clipped",      # its own clipping test
        "harsh_presence",              # sampled frequency, its own test
        "under_compressed_fader",      # time-varying, its own test
    }
    assert covered == set(R.all_recipes()), \
        f"no proxy check for {sorted(set(R.all_recipes()) - covered)}"


def test_over_compressed_solves_to_its_crest_ceiling(signals):
    """The compressor bisects for a *measured* crest factor, so the output
    should land on the ceiling rather than merely below it."""
    for severity in iss.severities():
        ceiling = R.PARAMETERS["over_compressed"][severity]["crest_ceiling_db"]
        result = _render("over_compressed", severity, signals)
        assert result.eligible
        assert abs(m.crest_factor_db(result.vocal) - ceiling) < 0.5, severity


def test_under_compressed_fader_applies_a_varying_gain(signals):
    before, _ = _proxy_inputs("under_compressed_fader", signals)
    spreads = []
    for severity in iss.severities():
        result = _render("under_compressed_fader", severity, signals, seed=0)
        assert result.eligible
        spreads.append(_applied_gain_spread_db(before, result.vocal))
    # A constant trim would show near-zero spread, and the ladder's variance
    # rises with severity.
    assert spreads[0] > 0.5, spreads
    assert spreads[0] < spreads[-1], spreads


def test_harsh_presence_adds_a_narrow_resonance(signals):
    """Its frequency is sampled per call, so the probe follows the seed."""
    from mixjudge.curriculum.recipes import _sample_harsh_freq
    freq = _sample_harsh_freq(np.random.default_rng(0))
    result = _render("harsh_presence", "severe", signals, seed=0)
    before = _band_relative(signals.vocal_full(), freq * 0.9, freq * 1.1)
    after = _band_relative(result.vocal, freq * 0.9, freq * 1.1)
    assert after - before > 0.1


def test_masking_dips_the_vocal_as_it_boosts_the_backing(signals):
    """Both halves of the mechanism, not just the backing boost."""
    lo, hi = _masking_band(signals)
    result = _render("masking_static", "severe", signals)
    assert result.eligible
    before = _band_relative(signals.vocal_full(), lo, hi)
    after = _band_relative(result.vocal, lo, hi)
    assert after < before, "the complementary vocal dip did not apply"
    expected = R.PARAMETERS["masking_static"]["severe"]["vocal_dip_db"]
    assert expected == pytest.approx(-6.0 * R.MASKING_DIP_FRACTION)


def test_too_wet_timing_shortens_the_predelay_as_severity_rises(signals):
    """Its fault is management, so its ladder is the predelay, not the amount."""
    predelays = [np.mean(R.PARAMETERS["too_wet_timing"][s]["predelay_ms_range"])
                 for s in iss.severities()]
    assert predelays[0] > predelays[1] > predelays[2]
    for severity in iss.severities():
        assert _render("too_wet_timing", severity, signals).eligible


# ── validation module ───────────────────────────────────────────────────────

def test_accepted_states_are_well_formed(signals):
    for recipe in R.all_recipes():
        for severity in iss.severities():
            result = _render(recipe, severity, signals)
            if not result.eligible:
                continue
            problems = V.state_problems(result, SR,
                                        expected_samples=signals.N)
            assert not problems, f"{recipe}/{severity}: {problems}"


def test_state_problems_detects_a_silent_state():
    result = R.RecipeResult(
        issue="muddy", recipe="muddy_tone", severity="mild",
        vocal=np.zeros(4096, dtype=np.float32),
        backing=np.zeros(4096, dtype=np.float32),
        eligible=True, reason="")
    kinds = {p.kind for p in V.state_problems(result, SR)}
    assert "silence" in kinds


def test_state_problems_detects_wrong_length_and_dtype():
    result = R.RecipeResult(
        issue="muddy", recipe="muddy_tone", severity="mild",
        vocal=np.full(100, 0.5, dtype=np.float64),
        backing=np.full(100, 0.5, dtype=np.float32),
        eligible=True, reason="")
    kinds = {p.kind for p in V.state_problems(result, SR, expected_samples=200)}
    assert "length" in kinds
    assert "dtype" in kinds


def test_result_is_truthy_only_when_eligible(signals):
    assert _render("muddy_tone", "medium", signals)
    assert not _render("too_loud_level_clipped", "mild", signals)

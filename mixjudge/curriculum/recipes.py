"""The 18 degradation recipes that realize the 11 issues.

Paper, Section 2:

    Each recipe follows three stages. First, an eligibility check determines
    whether the clip contains the audio material needed to express the issue.
    Second, the recipe applies a degradation at one of three severity levels:
    mild, medium, or severe. Then, most non-level recipes normalize the
    loudness of the affected source so that the intended issue is not
    confounded by an overall level change. Third, recipe-specific acceptance
    rules retain only states that satisfy recipe-specific acoustic checks,
    proxy thresholds, and safety conditions.

    These rules provide implementation-level filtering rather than perceptual
    validation.

That last sentence is the important one. A recipe accepting a state means the
edit landed measurably and safely — not that a listener confirmed it.

**Eligibility and acceptance are not a separate module.** Each recipe folds its
own pre-condition and post-condition into one call, which is why there is no
`applicability.py` here: the research implementation has no such live gate
either, and the two files that once played that role are retired there. A
retained result is the reliable pass signal.

Every recipe is two-stem-native. Even the level-only faults receive the backing,
because they need it for loudness and mix-contribution context.

**Severity constants are frozen.** They were set by a completed
expert-listening calibration pass. Changing one silently redefines what mild,
medium, and severe mean and invalidates comparison against every published
result.

This module requires pedalboard (GPL-3.0) through `mixjudge.curriculum.dsp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum import measurements as m
from mixjudge.curriculum.dsp import (
    apply_gain_db, compressor, duck_band, expander_band, peaking_eq, reverb,
    shelf_eq,
)

#: The pipeline's sample rate. CLAP resamples to 48 kHz at the model boundary.
SAMPLE_RATE = 44_100


@dataclass
class RecipeResult:
    """One attempt to render a state.

    `eligible` is the accept/reject decision — the thing a corpus builder acts
    on. It covers both "this fault could not be heard on this clip" and "the
    edit did not measurably land"; `reason` says which, and is empty only when
    a recipe accepted with nothing to add.

    Rejected results still carry audio, because the audio is often what you
    want to inspect to understand *why* it was rejected. Do not add it to a
    corpus.
    """

    issue: str
    recipe: str
    severity: str
    vocal: np.ndarray
    backing: np.ndarray
    eligible: bool
    reason: str
    parameters: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.eligible

    def __repr__(self) -> str:
        verdict = "accepted" if self.eligible else "rejected"
        tail = f": {self.reason}" if self.reason else ""
        return (f"RecipeResult({self.recipe}/{self.severity} "
                f"{verdict}{tail})")


# ── too_loud ────────────────────────────────────────────────────────────────
#
# Two recipes over one ladder, with inverted gates. `too_loud_level` is a clean
# level push and rejects if it clips; `too_loud_level_clipped` accepts only a
# genuinely-but-not-destructively clipped push. Neither trims loudness: the
# level shift *is* the degradation.

LOUD_LEVEL_LADDER = {"mild": 3, "medium": 6, "severe": 10.5}

#: Upper bound for the clipped variant: genuinely clipped, but not destroyed.
#: Anchored to a measured gap in the calibration pool's clipped-fraction
#: distribution.
TOO_LOUD_DESTROYED_FRAC = 0.20


def too_loud_level(vocal, backing, sr, severity, **kwargs):
    nominal_db = LOUD_LEVEL_LADDER[severity]
    out = apply_gain_db(vocal, sr, nominal_db)
    n = min(len(out), len(backing))
    blend = out[:n] + backing[:n]
    if m.is_clipping(out) or m.is_clipping(blend):
        return out, backing, False, \
            f"gain of {nominal_db}dB pushes vocal into clipping"
    return out, backing, True, ""


def too_loud_level_clipped(vocal, backing, sr, severity, **kwargs):
    """Same ladder as `too_loud_level`, gate inverted."""
    nominal_db = LOUD_LEVEL_LADDER[severity]
    out = apply_gain_db(vocal, sr, nominal_db)
    n = min(len(out), len(backing))
    blend = out[:n] + backing[:n]
    if not (m.is_clipping(out) or m.is_clipping(blend)):
        return out, backing, False, \
            f"gain of {nominal_db}dB stayed clean -- no clipping to demonstrate"
    frac = max(m.clip_fraction(out), m.clip_fraction(blend))
    if frac > TOO_LOUD_DESTROYED_FRAC:
        return out, backing, False, (
            f"gain of {nominal_db}dB clips {frac*100:.1f}% of samples -- too "
            f"destroyed (>{TOO_LOUD_DESTROYED_FRAC*100:.0f}%) to read as 'too "
            f"loud' rather than 'broken'")
    return out, backing, True, (
        f"gain of {nominal_db}dB clips {frac*100:.1f}% of samples -- audible, "
        f"not destroyed")


# ── too_quiet ───────────────────────────────────────────────────────────────

QUIET_LEVEL_LADDER = {"mild": -3, "medium": -6, "severe": -10.5}

#: The mix-RMS contribution that counts as "underwater". A small positive
#: number, not zero: adding any signal to a backing strictly raises mix RMS, so
#: contribution is always above zero.
QUIET_UNDERWATER_TARGET_DB = 0.3


def _solve_attenuation_for_contribution(vocal, backing, sr, target_db,
                                        lo_db=-60.0, hi_db=0.0):
    """Bisect for the largest gain whose mix contribution stays under target.

    Contribution is monotonic in gain, so there is a single crossing.
    """
    def contribution_at(g_db: float) -> float:
        return m.vocal_contribution_db(apply_gain_db(vocal, sr, g_db), backing)

    if contribution_at(hi_db) <= target_db:
        return hi_db
    if contribution_at(lo_db) > target_db:
        return lo_db
    lo, hi = lo_db, hi_db
    for _ in range(20):
        mid = (lo + hi) / 2
        if contribution_at(mid) <= target_db:
            lo = mid
        else:
            hi = mid
    return lo


def too_quiet_level(vocal, backing, sr, severity, **kwargs):
    """Attenuation, headroom-adapted per clip.

    A fixed -6 dB does not make an already-forward vocal sound buried. So the
    gain this clip's medium tier actually needs is solved against a measured
    mix-contribution target, and the whole ladder shifts by the same amount,
    keeping mild and severe at their original gaps from medium. `min` keeps the
    nominal value as a floor — the solve can only go deeper, never shallower.
    """
    nominal_db = QUIET_LEVEL_LADDER[severity]
    used_medium_db = min(
        QUIET_LEVEL_LADDER["medium"],
        _solve_attenuation_for_contribution(vocal, backing, sr,
                                            QUIET_UNDERWATER_TARGET_DB),
    )
    gap = nominal_db - QUIET_LEVEL_LADDER["medium"]
    db = used_medium_db + gap

    noise_floor_db = m.loudness_lufs(vocal, sr) - 40
    out = apply_gain_db(vocal, sr, db)
    if m.loudness_lufs(out, sr) < noise_floor_db:
        return out, backing, False, \
            "attenuation pushes vocal below its own noise floor"
    contribution_db = m.vocal_contribution_db(out, backing)
    if severity == "medium" and contribution_db > 0.5:
        return out, backing, False, (
            f"medium severity should reach 'underwater' (contribution "
            f"<=~+0.5dB), got {contribution_db:.1f}dB even after "
            f"headroom-adapting to {db:.1f}dB (nominal {nominal_db}dB)")
    reason = f"contribution to mix RMS: {contribution_db:+.1f}dB"
    if abs(db - nominal_db) > 0.05:
        reason += (f" (gain adapted {nominal_db:+.1f}->{db:+.1f}dB for this "
                   f"clip's own forwardness)")
    return out, backing, True, reason


# ── muddy ───────────────────────────────────────────────────────────────────

MUDDY_CLASH_LADDER = {"mild": (2.5, 1.1), "medium": (4.5, 0.9),
                      "severe": (6.5, 0.6)}


def muddy_tone(vocal, backing, sr, severity, **kwargs):
    """Low-mid bell buildup, loudness-trimmed."""
    has_energy = m.band_energy_db(vocal, sr, 150, 600) > m.rms_db(vocal) - 20
    already_hpf = m.band_energy_db(vocal, sr, 60, 200) < m.rms_db(vocal) - 30
    if not has_energy or already_hpf:
        return vocal, backing, False, \
            "vocal lacks natural 150-600Hz energy (or already high-passed)"

    if severity == "mild":
        out = peaking_eq(vocal, sr, 220, 2.5, q=1.0)
        ratio = 0.3
    elif severity == "medium":
        out = peaking_eq(vocal, sr, 220, 4.5, q=1.0)
        out = peaking_eq(out, sr, 500, 3.0, q=1.2)
        ratio = 0.6
    else:
        out = peaking_eq(vocal, sr, 220, 8.5, q=1.0)
        out = peaking_eq(out, sr, 500, 6.5, q=1.2)
        out = peaking_eq(out, sr, 3000, -3.0, q=0.8)
        ratio = 1.0
    out = (1 - ratio) * vocal + ratio * out
    out = m.loudness_trim(out.astype(np.float32), vocal, sr)[0]
    return out, backing, True, ""


def muddy_clash(vocal, backing, sr, severity, **kwargs):
    """The vocal is boosted into the 200-500 Hz zone the backing occupies.

    The vocal is the invader here and the backing is untouched, which is what
    distinguishes this from `masking`, where the backing invades.

    Gated on temporal coincidence — energy in the same band at the same time,
    not merely both present — then verified by a mute test: remove the
    backing's 200-500 Hz content and confirm the vocal's relative prominence
    there actually rises, meaning real interference existed.
    """
    n = min(len(vocal), len(backing))
    vocal, backing = vocal[:n], backing[:n]
    v_env = m.band_envelope(vocal, sr, 200, 500)
    b_env = m.band_envelope(backing, sr, 200, 500)

    if m.band_energy_db(vocal, sr, 200, 500) < m.rms_db(vocal) - 25:
        return vocal, backing, False, \
            "vocal has no real 200-500Hz presence (its fundamental range)"
    if m.band_energy_db(backing, sr, 200, 500) < m.rms_db(backing) - 30:
        return vocal, backing, False, \
            "band has no content in 200-500Hz to boost"

    coincidence = (np.corrcoef(v_env, b_env)[0, 1]
                   if (np.std(b_env) > 1e-6 and np.std(v_env) > 1e-6) else 0.0)
    if coincidence < 0.15:
        return vocal, backing, False, (
            f"vocal and band's 200-500Hz energy don't temporally coincide "
            f"(r={coincidence:.2f}) -- this pair could never produce real clash")

    db, q = MUDDY_CLASH_LADDER[severity]
    out = peaking_eq(vocal, sr, 350, db, q=q)
    out = m.loudness_trim(out, vocal, sr)[0]

    backing_muted = m.mute_band(backing, sr, 200, 500)
    blend_present_db = m.band_energy_db(out[:n] + backing[:n], sr, 200, 500)
    blend_muted_db = m.band_energy_db(out[:n] + backing_muted[:n], sr, 200, 500)
    out_band_db = m.band_energy_db(out, sr, 200, 500)
    prominence_present = out_band_db - blend_present_db
    prominence_muted = out_band_db - blend_muted_db
    mute_test_gain = prominence_muted - prominence_present
    if mute_test_gain < 2.0:
        return out, backing, False, (
            f"mute-test gain only {mute_test_gain:.1f}dB -- boost didn't create "
            f"audible interference despite passing preconditions "
            f"(r={coincidence:.2f})")
    return out, backing, True, (
        f"temporal coincidence r={coincidence:.2f}, mute-test gain "
        f"{mute_test_gain:.1f}dB")


# ── thin ────────────────────────────────────────────────────────────────────

THIN_TILT_RATIO = {"mild": 0.4, "medium": 0.7, "severe": 1.0}
THIN_BODY_LADDER = {"mild": -3, "medium": -5, "severe": -7}

#: Above this, the 100-300 Hz zone is already boxy, and cutting it would read
#: as removing mud rather than creating thinness. Isolates the measured top
#: cluster of the calibration pool's spread.
THIN_ALREADY_ELEVATED_DB = -4.0


def thin_presence_tilt(vocal, backing, sr, severity, **kwargs):
    """Boost presence, cut the low end.

    Presence-**dominant**, not presence-deficient. An earlier version did the
    opposite and was confirmed by ear to read as mud rather than thinness.
    """
    pre_peak = m.band_energy_db(vocal, sr, 2500, 3000) - m.rms_db(vocal)
    if pre_peak > -3:
        return vocal, backing, False, \
            "vocal already has an extreme/clipped peak near 3kHz"

    ratio = THIN_TILT_RATIO[severity]
    if severity == "severe":
        out = peaking_eq(vocal, sr, 2700, 3.6, q=1.0)
        out = peaking_eq(out, sr, 750, 2.0, q=1.2)
        out = peaking_eq(out, sr, 300, -3.0, q=1.0)
    else:
        out = peaking_eq(vocal, sr, 2700, 1.8, q=1.0)
        out = peaking_eq(out, sr, 750, 1.0, q=1.2)
        out = peaking_eq(out, sr, 300, -1.5, q=1.0)
    out = (1 - ratio) * vocal + ratio * out
    out = m.loudness_trim(out.astype(np.float32), vocal, sr)[0]
    ok = m.band_energy_db(vocal, sr, 200, 600) > m.rms_db(vocal) - 25
    return out, backing, ok, ("" if ok
                              else "vocal lacks audible body content to cut")


def thin_body_deficit(vocal, backing, sr, severity, **kwargs):
    """Cut the low-mid body."""
    db = THIN_BODY_LADDER[severity]
    out = peaking_eq(vocal, sr, 136, db, q=1.0)
    out = peaking_eq(out, sr, 225, db, q=1.0)
    out = m.loudness_trim(out, vocal, sr)[0]
    zone_delta = m.band_energy_db(vocal, sr, 100, 300) - m.rms_db(vocal)
    already_elevated = zone_delta > THIN_ALREADY_ELEVATED_DB
    lacks_energy = zone_delta <= -25
    ok = not (lacks_energy or already_elevated)
    if lacks_energy:
        reason = "vocal has little natural energy in 100-300Hz"
    elif already_elevated:
        reason = (f"vocal's 100-300Hz zone is already elevated "
                  f"({zone_delta:+.1f}dB vs its own level) -- cutting here "
                  f"would read as removing mud, not creating thinness")
    else:
        reason = ""
    return out, backing, ok, reason


# ── harsh ───────────────────────────────────────────────────────────────────

HARSH_PRESENCE_LADDER = {"mild": 4, "medium": 8, "severe": 12}
HARSH_SIBILANCE_LADDER = {"mild": 2.5, "medium": 9.5, "severe": 15.0}


def _sample_harsh_freq(rng: np.random.Generator) -> float:
    """Draw a resonance frequency from a population-level distribution.

    Sampled, never detected per clip: a tight 2.5-4 kHz core, an occasional
    wider 2-5 kHz draw, a rare further tail, and a rare mic-specific outlier.
    So `harsh` is not one fixed EQ curve across the corpus.
    """
    r = rng.random()
    if r < 0.80:
        return rng.uniform(2500, 4000)
    elif r < 0.95:
        return rng.uniform(2000, 5000)
    elif r < 0.99:
        return rng.uniform(5000, 12000)
    else:
        return rng.uniform(12000, 13500)


def harsh_presence(vocal, backing, sr, severity, seed=0, **kwargs):
    """Narrow resonant boost at a sampled frequency, loudness-trimmed."""
    rng = np.random.default_rng(seed)
    freq = _sample_harsh_freq(rng)
    db = HARSH_PRESENCE_LADDER[severity]
    out = peaking_eq(vocal, sr, freq, db, q=3.0)
    out = m.loudness_trim(out, vocal, sr)[0]
    n = min(len(out), len(backing))
    blend = out[:n] + backing[:n]
    if m.is_clipping(out) or m.is_clipping(blend):
        return out, backing, False, \
            f"boost at {freq:.0f}Hz pushes vocal into clipping"
    ok = m.rms_db(vocal) - m.band_energy_db(vocal, sr, freq * 0.9,
                                            freq * 1.1) < 30
    return out, backing, ok, (f"sampled frequency: {freq:.0f} Hz"
                              + ("" if ok else " (little headroom there)"))


def harsh_sibilance(vocal, backing, sr, severity, seed=0, **kwargs):
    """Envelope-triggered band boost — the sibilant bursts, not the whole band.

    Deliberately **not** loudness-trimmed. The untouched majority of the clip
    already sits at the correct level, and a broadband trim would turn the whole
    clip down to compensate for a transient boost, cancelling the fault.
    """
    rng = np.random.default_rng(seed)
    hi = 14000 if rng.random() < 0.3 else 10000
    db = HARSH_SIBILANCE_LADDER[severity]
    env = m.band_envelope(vocal, sr, 4000, hi, win_ms=10)
    thr_db = float(np.percentile(20 * np.log10(env + 1e-9), 95))
    out = expander_band(vocal, sr, 4000, hi, threshold_db=thr_db,
                        boost_db=db, attack_ms=1.5)
    sib_energy = m.band_energy_db(vocal, sr, 4000, hi)
    ok = sib_energy > m.rms_db(vocal) - 35
    n = min(len(out), len(backing))
    blend = out[:n] + backing[:n]
    if ok and (m.is_clipping(out) or m.is_clipping(blend)):
        return out, backing, False, "sibilance boost pushes vocal into clipping"
    return out, backing, ok, ("" if ok
                              else "not enough detectable sibilant content")


# ── dull ────────────────────────────────────────────────────────────────────

DULL_AIR_FREQ = 12000
DULL_AIR_LADDER = {"mild": -8, "medium": -12, "severe": -16}


def dull_air(vocal, backing, sr, severity, **kwargs):
    """High-shelf cut at a fixed corner, loudness-trimmed.

    The corner stays at 12 kHz across severities rather than moving lower, so
    severe reads as more air loss rather than as cutting into presence.
    """
    db = DULL_AIR_LADDER[severity]
    out = shelf_eq(vocal, sr, DULL_AIR_FREQ, db, kind="high")
    out = m.loudness_trim(out, vocal, sr)[0]
    ok = m.band_energy_db(vocal, sr, 10000, 16000) > m.rms_db(vocal) - 30
    return out, backing, ok, (
        "" if ok else "vocal already band-limited, little HF content to cut")


# ── too_wet ─────────────────────────────────────────────────────────────────
#
# Two recipes splitting the fault along two axes: quantity (how much reverb)
# and timing (how badly managed). Neither has a rejecting branch — every return
# path accepts.

TOO_WET_QUANTITY_LADDER = {
    "mild":   ((0.25, 0.35), (0.14, 0.19), 0),
    "medium": ((0.5, 0.7), (0.20, 0.28), 0),
    "severe": ((0.8, 1.2), (0.30, 0.40), 0),
}


def too_wet_quantity(vocal, backing, sr, severity, seed=0,
                     backend="schroeder", **kwargs):
    """Reverb added on the amount axis; predelay and ducking stay correct."""
    rng = np.random.default_rng(seed)
    (dlo, dhi), (mlo, mhi), metallic = TOO_WET_QUANTITY_LADDER[severity]
    decay, mix = rng.uniform(dlo, dhi), rng.uniform(mlo, mhi)
    out = reverb(vocal, sr, decay, mix, predelay_ms=150, hp_hz=0.0,
                 metallic_shelf_db=metallic, seed=seed, backend=backend)
    out = m.loudness_trim(out, vocal, sr)[0]
    return out, backing, True, ""


def too_wet_timing(vocal, backing, sr, severity, seed=0,
                   backend="schroeder", **kwargs):
    """Reverb added on the timing axis: mismanaged predelay and ducking.

    Decay and mix stay modest; what degrades is the send's management. At mild
    the predelay is long and the send ducks well under the dry vocal; at severe
    there is effectively no predelay and almost no ducking.
    """
    rng = np.random.default_rng(seed)
    decay = 1.0
    if severity == "mild":
        predelay, duck, send_mix = rng.uniform(130, 170), 0.8, 0.45
    elif severity == "medium":
        predelay, duck, send_mix = rng.uniform(60, 90), 0.45, 0.45
    else:
        predelay, duck, send_mix = rng.uniform(0, 20), 0.15, 0.45
    wet = reverb(vocal, sr, decay, 1.0, predelay_ms=predelay, hp_hz=200,
                 seed=seed, backend=backend)
    wet_only = wet - vocal
    if duck > 0:
        wet_only = duck_band(wet_only, vocal, sr, depth_frac=duck)
    out = vocal + send_mix * wet_only
    out = m.loudness_trim(out.astype(np.float32), vocal, sr)[0]
    return out, backing, True, ""


# ── too_dry ─────────────────────────────────────────────────────────────────

DEREVERB_LADDER = {"mild": 0.25, "medium": 0.6, "severe": 1.0}
BAND_CONTRAST_LADDER = {"mild": (0.4, 0.13), "medium": (0.6, 0.2),
                        "severe": (0.9, 0.3)}

#: Below this, the dry signal is indistinguishable from the source and there is
#: nothing real to remove.
DEREVERB_MIN_DIFFERENCE_DB = -32.0


def _dereverb_vocal(x: np.ndarray, sr: int) -> np.ndarray:
    """Run the machine-learned dereverb model, if it is installed.

    This is the **optional** path. `too_dry_dereverb` takes the dry signal as
    an argument, and that is the primary interface: it makes the recipe
    deterministic, testable offline, and free of a model download. This
    function exists only for callers reproducing the original end-to-end
    behaviour, and needs the `[dereverb]` extra.
    """
    import glob
    import os
    import tempfile

    import soundfile as sf

    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise ImportError(
            "too_dry_dereverb needs either an explicit `dry_vocal=` argument "
            "(the recommended path -- deterministic, no download) or the "
            "optional dereverb model: pip install 'mixjudge[dereverb]'"
        ) from exc

    workdir = tempfile.mkdtemp(prefix="mixjudge_dereverb_")
    separator = Separator(output_dir=workdir)
    separator.load_model(model_filename="UVR-DeEcho-DeReverb.pth")

    in_path = os.path.join(workdir, "in.wav")
    sf.write(in_path, x, sr)
    out_files = separator.separate(in_path)
    no_reverb = [f for f in out_files if "No Reverb" in f][0]
    full_path = (no_reverb if os.path.isabs(no_reverb)
                 else os.path.join(workdir, no_reverb))
    y, _ = sf.read(full_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    for f in glob.glob(os.path.join(workdir, "in*")):
        os.remove(f)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    else:
        y = y[: len(x)]
    return y.astype(np.float32)


def dereverb_blend(vocal: np.ndarray, sr: int, severity: str,
                   dry_vocal: np.ndarray) -> np.ndarray:
    """Blend toward a dry version by the severity's ratio, then trim loudness.

    Separated from the recipe so a caller rendering all three severities of one
    clip runs the expensive dereverb once.
    """
    ratio = DEREVERB_LADDER[severity]
    out = (1 - ratio) * vocal + ratio * dry_vocal
    return m.loudness_trim(out.astype(np.float32), vocal, sr)[0]


def too_dry_dereverb(vocal, backing, sr, severity, dry_vocal=None, **kwargs):
    """Remove real reverberation by blending toward a dereverbed vocal.

    Pass `dry_vocal` — the dereverbed signal. Omitting it invokes the optional
    machine-learned model, which downloads weights on first use.

    This recipe trims loudness to the clean vocal, but note that removing real
    energy *is* the fault here, so the trim does not undo the edit.
    """
    if dry_vocal is None:
        dry_vocal = _dereverb_vocal(vocal, sr)

    rel_mad_db = (20 * np.log10(float(np.mean(np.abs(dry_vocal - vocal)))
                                + 1e-12) - m.rms_db(vocal))
    if rel_mad_db < DEREVERB_MIN_DIFFERENCE_DB:
        return vocal, backing, False, (
            f"dereverb model's output barely differs from the source "
            f"({rel_mad_db:.1f}dB relative to its own level) -- source likely "
            f"already dry, nothing real to remove")

    out = dereverb_blend(vocal, sr, severity, dry_vocal)

    change = float(np.mean(np.abs(out - vocal)))
    if change <= 1e-4:
        return out, backing, False, (
            f"dereverb produced no measurable change (change={change:.5f}) -- "
            f"source likely already dry")
    return out, backing, True, (
        f"real ML dereverb (UVR-DeEcho-DeReverb) applied, "
        f"change={change:.5f}, source rel_mad_db={rel_mad_db:.1f}")


def too_dry_band_contrast(vocal, backing, sr, severity, **kwargs):
    """Reduce the wetness contrast from the other side: wet the **backing**.

    The vocal is untouched. Trims the backing to its own clean level. Has no
    rejecting branch.
    """
    decay, mix = BAND_CONTRAST_LADDER[severity]
    backing_out = reverb(backing, sr, decay, mix, predelay_ms=10, seed=1)
    backing_out = m.loudness_trim(backing_out, backing, sr)[0]
    reason = ("severe capped to moderate (contrast must stay within normal "
              "reverb range)" if severity == "severe" else "")
    return vocal, backing_out, True, reason


# ── over_compressed ─────────────────────────────────────────────────────────

OC_CEILING = {"mild": 16, "medium": 13, "severe": 10}
OCP_MIX = {"mild": 0.30, "medium": 0.45, "severe": 0.60}

#: Below this crest factor there is no natural dynamic range left to flatten.
OC_MIN_CREST = 2.0


def _crest_factor(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))
                 / (np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9))


def over_compressed(vocal, backing, sr, severity, **kwargs):
    """Wideband compression solved to a target peak-to-RMS ceiling.

    The loudness trim is **one-sided**: it only pulls down if compression plus
    makeup left the result louder. Boosting back up would inflate the crest
    factor in the wrong direction.
    """
    ceiling_db = OC_CEILING[severity]
    if _crest_factor(vocal) < OC_MIN_CREST:
        return vocal, backing, False, \
            "vocal already has little natural dynamic range to flatten"

    out = compressor(vocal, sr, ceiling_over_rms_db=ceiling_db, makeup_db=6)
    if m.loudness_lufs(out, sr) > m.loudness_lufs(vocal, sr):
        out = m.loudness_trim(out, vocal, sr)[0]
    return out, backing, True, ""


def over_compressed_parallel(vocal, backing, sr, severity, **kwargs):
    """Parallel ("New York") compression: dry vocal plus a heavily-limited copy.

    The crushed branch is level-matched to the dry branch before blending, so
    `mix` is a genuine mix proportion rather than a loudness trick. Skipping
    that match is known to flatten dynamics *more* than plain
    `over_compressed` at mild severity, which would invert the ladder.
    """
    if _crest_factor(vocal) < OC_MIN_CREST:
        return vocal, backing, False, \
            "vocal already has little natural dynamic range to flatten"

    mix = OCP_MIX[severity]
    wet = compressor(vocal, sr, ceiling_over_rms_db=6, makeup_db=5)

    lufs_dry, lufs_wet = m.loudness_lufs(vocal, sr), m.loudness_lufs(wet, sr)
    if abs(lufs_dry - lufs_wet) < 30.0:
        gain_db = lufs_dry - lufs_wet
        wet = (wet.astype(np.float64)
               * (10.0 ** (gain_db / 20.0))).astype(np.float32)

    out = (1 - mix) * vocal + mix * wet
    out = out.astype(np.float32)
    if m.loudness_lufs(out, sr) > m.loudness_lufs(vocal, sr):
        out = m.loudness_trim(out, vocal, sr)[0]
    return out, backing, True, ""


# ── under_compressed ────────────────────────────────────────────────────────

FADER_LADDER = {"mild": (2.0, 1.5), "medium": (4.0, 1.0),
                "severe": (5.0, 0.85)}


def under_compressed_fader(vocal, backing, sr, severity, seed=0, **kwargs):
    """An unsteady hand on the fader: smooth, content-independent level drift.

    Rejects a clip with no real band behind the vocal — uncontrolled dynamics
    are a fault relative to an arrangement, and on a near-solo vocal there is
    nothing for the level to be inconsistent against.
    """
    variance_db, time_const_s = FADER_LADDER[severity]
    if m.loudness_lufs(backing, sr) < m.loudness_lufs(vocal, sr) - 20:
        return vocal, backing, False, \
            "band too quiet relative to vocal -- fault needs a full band behind it"
    out = m.random_fader_gain(vocal, sr, variance_db,
                              time_const_s=time_const_s, seed=seed)
    out = m.loudness_trim(out, vocal, sr)[0]
    return out, backing, True, ""


# ── masking ─────────────────────────────────────────────────────────────────

MASKING_BOOST_LADDER = {"mild": 3.0, "medium": 4.5, "severe": 6.0}

#: The vocal's complementary dip, as a fraction of the backing stem's boost.
MASKING_DIP_FRACTION = 0.40

#: A stem further than this below the reconstructed backing's own level in the
#: target band does not really correspond to the vocal's presence peak.
CORRESPONDENCE_GAP_DB = 10.0

#: A stem further than this below the rest of the mix cannot be audibly boosted
#: against it, however well it corresponds.
AUDIBILITY_GAP_DB = 11.0


def _band_around(f_peak: float) -> tuple[float, float]:
    """The 1/3-octave band centred on `f_peak`."""
    return f_peak / 2 ** (1 / 6), f_peak * 2 ** (1 / 6)


def select_competing_stem(stems: dict, f_peak: float, sr: int) -> dict:
    """Pick which non-vocal stem genuinely competes with the vocal at f_peak.

    Ranked fallback: walk the candidates by band energy, descending, and take
    the first whose own audibility against the sum of every *other* stem clears
    `AUDIBILITY_GAP_DB`. A stem that scores highest on raw correspondence but
    is nearly silent against the rest of the mix is not a real masker.

    Returns a dict with `ok`, `reason`, and on success `winner`,
    `winner_audio`, and `rest_audio`.
    """
    if not stems:
        return {"ok": False,
                "reason": "no non-vocal stems provided for per-stem targeting"}

    lo, hi = _band_around(f_peak)
    energies = {sid: m.band_energy_db(crop, sr, lo, hi)
                for sid, crop in stems.items()}
    recon_backing = None
    for crop in stems.values():
        recon_backing = (crop.copy() if recon_backing is None
                         else recon_backing + crop)
    backing_band_db = m.band_energy_db(recon_backing, sr, lo, hi)

    def _rest_sum(exclude_sid: str) -> np.ndarray:
        rest = None
        for sid, crop in stems.items():
            if sid == exclude_sid:
                continue
            rest = crop.copy() if rest is None else rest + crop
        return rest if rest is not None else np.zeros_like(recon_backing)

    ranked = sorted(energies, key=energies.get, reverse=True)
    top_sid = ranked[0]
    top_gap = backing_band_db - energies[top_sid]
    if top_gap > CORRESPONDENCE_GAP_DB:
        return {"ok": False, "reason": (
            f"no individual stem has real correspondence to the vocal's f_peak "
            f"zone ({lo:.0f}-{hi:.0f}Hz): best is {top_gap:.1f}dB below the "
            f"reconstructed bed's own level there "
            f"(floor {CORRESPONDENCE_GAP_DB}dB)")}

    chosen = None
    tried = []
    for sid in ranked:
        corr_gap = backing_band_db - energies[sid]
        if corr_gap > CORRESPONDENCE_GAP_DB:
            break
        rest_sum = _rest_sum(sid)
        audibility_gap = m.rms_db(rest_sum) - m.rms_db(stems[sid])
        tried.append((sid, audibility_gap))
        if audibility_gap <= AUDIBILITY_GAP_DB:
            chosen = (sid, rest_sum)
            break

    if chosen is None:
        detail = "; ".join(f"{sid!r} ({ag:.1f}dB)" for sid, ag in tried)
        return {"ok": False, "reason": (
            f"every stem with real f_peak-zone correspondence is too quiet to "
            f"be audibly boosted against the rest of the mix "
            f"(floor {AUDIBILITY_GAP_DB}dB): tried {detail}")}

    winner_sid, rest_audio = chosen
    return {
        "ok": True, "reason": "",
        "winner": winner_sid,
        "winner_audio": stems[winner_sid].astype(np.float32),
        "rest_audio": rest_audio.astype(np.float32),
    }


def _masking_pregate(vocal, backing, sr, stems):
    if m.loudness_lufs(vocal, sr) <= -45:
        return None, False, "vocal too quiet already to demonstrate masking"
    band_potential = m.band_energy_db(backing, sr, 150, 5000) - m.rms_db(backing)
    if band_potential < -20:
        return None, False, \
            "band lacks natural energy/density across the wide target range"

    n = min(len(vocal), len(backing))
    v_env = m.band_envelope(vocal[:n], sr, 300, 3500)
    b_env = m.band_envelope(backing[:n], sr, 300, 3500)
    coincidence = (np.corrcoef(v_env, b_env)[0, 1]
                   if (np.std(b_env) > 1e-6 and np.std(v_env) > 1e-6) else 0.0)
    if coincidence < 0.15:
        return None, False, (
            f"vocal and band's 300-3500Hz energy don't temporally coincide "
            f"(r={coincidence:.2f}) -- this pair could never produce real "
            f"broadband masking")

    f_peak = m.prominent_band(vocal, sr, 500, 5000)

    winner = select_competing_stem(stems, f_peak, sr)
    if not winner["ok"]:
        return None, False, \
            f"per-stem correspondence gate failed: {winner['reason']}"

    length = min(len(vocal), len(backing), len(winner["winner_audio"]),
                 len(winner["rest_audio"]))
    return {
        "f_peak": f_peak, "winner": winner,
        "winner_audio": winner["winner_audio"][:length],
        "rest_audio": winner["rest_audio"][:length],
    }, True, ""


def _boost_and_dip(vocal, pre, sr, severity):
    f_peak = pre["f_peak"]
    winner_audio, rest_audio = pre["winner_audio"], pre["rest_audio"]

    db = MASKING_BOOST_LADDER[severity]
    boosted_winner = peaking_eq(winner_audio, sr, f_peak, db, q=0.3)
    # Uncompensated on purpose: no loudness-hold trim on the boosted stem or
    # the resulting backing. The winner is selected for having concentrated
    # energy at f_peak, so boosting there raises its own loudness
    # substantially, and renormalizing it would cancel almost the entire boost.
    backing_out = boosted_winner + rest_audio

    dip_db = db * MASKING_DIP_FRACTION
    vocal_out = peaking_eq(vocal, sr, f_peak, -dip_db, q=3.0)
    vocal_out = m.loudness_trim(vocal_out, vocal, sr)[0]
    return {"boosted_winner": boosted_winner, "backing_out": backing_out,
            "vocal_out": vocal_out}


def masking_static(vocal, backing, sr, severity, stems=None, **kwargs):
    """One genuinely-competing backing stem is elevated at the vocal's peak.

    `f_peak` is measured per clip — where *this* vocal projects — rather than a
    fixed universal spot, and the elevated stem is a real competing stem rather
    than the whole backing. A small complementary dip is applied to the vocal at
    the same point.

    Needs `stems`: a mapping of stem name to audio for the non-vocal sources.
    Without it the per-stem gate cannot run and the state is refused.
    """
    pre, ok, reason = _masking_pregate(vocal, backing, sr, stems or {})
    if not ok:
        return vocal, backing, False, reason

    staged = _boost_and_dip(vocal, pre, sr, severity)
    vocal_out, backing_out = staged["vocal_out"], staged["backing_out"]

    n = min(len(vocal_out), len(backing_out))
    backing_muted = m.mute_band(backing_out, sr, 150, 5000)
    prominence_present = m.rms_db(vocal_out) - m.band_energy_db(
        (vocal_out[:n] + backing_out[:n]), sr, 150, 5000)
    prominence_muted = m.rms_db(vocal_out) - m.band_energy_db(
        (vocal_out[:n] + backing_muted[:n]), sr, 150, 5000)
    mute_test_gain = prominence_muted - prominence_present
    if mute_test_gain < 2.0:
        return vocal_out, backing_out, False, (
            f"mute-test gain only {mute_test_gain:.1f}dB -- elevation not "
            f"broad/strong enough to mask")

    blend = vocal_out[:n] + backing_out[:n]
    if (m.is_clipping(staged["boosted_winner"]) or m.is_clipping(backing_out)
            or m.is_clipping(blend)):
        return vocal_out, backing_out, False, (
            "boosted stem, resulting bed, or final blend clips -- reject per "
            "the standard clipping gate")

    return vocal_out, backing_out, True, (
        f"mute-test gain {mute_test_gain:.1f}dB "
        f"(boosted stem: {pre['winner']['winner']!r})")


# ── registry and entry point ────────────────────────────────────────────────

#: `issue -> {recipe_name: callable}`. The canonical roster: 11 issues, 18
#: recipes. Several issues use more than one recipe so that an issue is not
#: tied to a single signal transformation.
REGISTRY: dict[str, dict] = {
    "too_loud": {"too_loud_level": too_loud_level,
                 "too_loud_level_clipped": too_loud_level_clipped},
    "too_quiet": {"too_quiet_level": too_quiet_level},
    "muddy": {"muddy_tone": muddy_tone, "muddy_clash": muddy_clash},
    "thin": {"thin_presence_tilt": thin_presence_tilt,
             "thin_body_deficit": thin_body_deficit},
    "harsh": {"harsh_presence": harsh_presence,
              "harsh_sibilance": harsh_sibilance},
    "dull": {"dull_air": dull_air},
    "too_wet": {"too_wet_quantity": too_wet_quantity,
                "too_wet_timing": too_wet_timing},
    "too_dry": {"too_dry_dereverb": too_dry_dereverb,
                "too_dry_band_contrast": too_dry_band_contrast},
    "over_compressed": {"over_compressed": over_compressed,
                        "over_compressed_parallel": over_compressed_parallel},
    "under_compressed": {"under_compressed_fader": under_compressed_fader},
    "masking": {"masking_static": masking_static},
}

#: Recipes that do not normalize the loudness of the affected source, and why.
#: The paper's "most non-level recipes normalize" is exactly this exception
#: list; loudness trimming is not a global invariant.
NO_LOUDNESS_TRIM = {
    "too_loud_level": "the level push is the fault",
    "too_loud_level_clipped": "the level push is the fault",
    "too_quiet_level": "the attenuation is the fault",
    "harsh_sibilance":
        "a broadband trim would turn the whole clip down to compensate for a "
        "transient boost, cancelling the fault",
    "too_dry_band_contrast": "trims the backing, not the vocal",
}

#: The severity-dependent parameters each recipe applies, for inspection.
#: Derived from the same module-level constants the recipes read, so this
#: cannot drift from what actually runs.
PARAMETERS: dict[str, dict] = {
    "too_loud_level": {s: {"gain_db": v} for s, v in LOUD_LEVEL_LADDER.items()},
    "too_loud_level_clipped": {
        s: {"gain_db": v, "max_clipped_fraction": TOO_LOUD_DESTROYED_FRAC}
        for s, v in LOUD_LEVEL_LADDER.items()},
    "too_quiet_level": {
        s: {"nominal_gain_db": v,
            "contribution_target_db": QUIET_UNDERWATER_TARGET_DB,
            "note": "gain is solved per clip; nominal is a floor"}
        for s, v in QUIET_LEVEL_LADDER.items()},
    "muddy_tone": {
        "mild": {"bells_hz_db_q": [(220, 2.5, 1.0)], "wet_ratio": 0.3},
        "medium": {"bells_hz_db_q": [(220, 4.5, 1.0), (500, 3.0, 1.2)],
                   "wet_ratio": 0.6},
        "severe": {"bells_hz_db_q": [(220, 8.5, 1.0), (500, 6.5, 1.2),
                                     (3000, -3.0, 0.8)], "wet_ratio": 1.0},
    },
    "muddy_clash": {s: {"bell_hz": 350, "gain_db": db, "q": q}
                    for s, (db, q) in MUDDY_CLASH_LADDER.items()},
    "thin_presence_tilt": {
        "mild": {"bells_hz_db_q": [(2700, 1.8, 1.0), (750, 1.0, 1.2),
                                   (300, -1.5, 1.0)], "wet_ratio": 0.4},
        "medium": {"bells_hz_db_q": [(2700, 1.8, 1.0), (750, 1.0, 1.2),
                                     (300, -1.5, 1.0)], "wet_ratio": 0.7},
        "severe": {"bells_hz_db_q": [(2700, 3.6, 1.0), (750, 2.0, 1.2),
                                     (300, -3.0, 1.0)], "wet_ratio": 1.0},
    },
    "thin_body_deficit": {s: {"bells_hz": [136, 225], "gain_db": db, "q": 1.0}
                          for s, db in THIN_BODY_LADDER.items()},
    "harsh_presence": {
        s: {"gain_db": db, "q": 3.0,
            "freq_hz": "sampled per call from a population distribution"}
        for s, db in HARSH_PRESENCE_LADDER.items()},
    "harsh_sibilance": {
        s: {"boost_db": db, "band_hz": [4000, "10000 or 14000, sampled"],
            "threshold": "95th percentile of the band's own envelope"}
        for s, db in HARSH_SIBILANCE_LADDER.items()},
    "dull_air": {s: {"shelf_hz": DULL_AIR_FREQ, "gain_db": db, "kind": "high"}
                 for s, db in DULL_AIR_LADDER.items()},
    "too_wet_quantity": {
        s: {"decay_s_range": list(d), "wet_mix_range": list(mix),
            "predelay_ms": 150, "metallic_shelf_db": met}
        for s, (d, mix, met) in TOO_WET_QUANTITY_LADDER.items()},
    "too_wet_timing": {
        "mild": {"decay_s": 1.0, "predelay_ms_range": [130, 170],
                 "duck_depth": 0.8, "send_mix": 0.45, "hp_hz": 200},
        "medium": {"decay_s": 1.0, "predelay_ms_range": [60, 90],
                   "duck_depth": 0.45, "send_mix": 0.45, "hp_hz": 200},
        "severe": {"decay_s": 1.0, "predelay_ms_range": [0, 20],
                   "duck_depth": 0.15, "send_mix": 0.45, "hp_hz": 200},
    },
    "too_dry_dereverb": {
        s: {"dry_blend_ratio": r,
            "min_source_difference_db": DEREVERB_MIN_DIFFERENCE_DB}
        for s, r in DEREVERB_LADDER.items()},
    "too_dry_band_contrast": {
        s: {"backing_decay_s": d, "backing_wet_mix": mix, "predelay_ms": 10}
        for s, (d, mix) in BAND_CONTRAST_LADDER.items()},
    "over_compressed": {
        s: {"crest_ceiling_db": c, "makeup_db": 6, "min_input_crest": OC_MIN_CREST}
        for s, c in OC_CEILING.items()},
    "over_compressed_parallel": {
        s: {"parallel_mix": mix, "wet_crest_ceiling_db": 6, "wet_makeup_db": 5,
            "min_input_crest": OC_MIN_CREST}
        for s, mix in OCP_MIX.items()},
    "under_compressed_fader": {
        s: {"variance_db": v, "time_constant_s": t}
        for s, (v, t) in FADER_LADDER.items()},
    "masking_static": {
        s: {"stem_boost_db": db, "vocal_dip_db": -db * MASKING_DIP_FRACTION,
            "stem_boost_q": 0.3, "vocal_dip_q": 3.0,
            "f_peak_hz": "the vocal's own measured presence peak, 500-5000Hz"}
        for s, db in MASKING_BOOST_LADDER.items()},
}


def recipes_for(issue: str) -> tuple[str, ...]:
    """Every recipe name that realizes one issue."""
    iss.require_issue(issue)
    return tuple(REGISTRY[issue])


def all_recipes() -> tuple[str, ...]:
    """All 18 recipe names, in issue-panel order."""
    return tuple(r for issue in iss.issues() for r in REGISTRY[issue])


def issue_of(recipe: str) -> str:
    """Which issue a recipe realizes."""
    for issue, recipes in REGISTRY.items():
        if recipe in recipes:
            return issue
    raise KeyError(f"{recipe!r} is not a curriculum recipe. The 18 are: "
                   f"{', '.join(all_recipes())}")


def trims_loudness(recipe: str) -> bool:
    """Whether this recipe normalizes the affected source's loudness."""
    issue_of(recipe)
    return recipe not in NO_LOUDNESS_TRIM


def measure(vocal: np.ndarray, backing: np.ndarray, sr: int) -> dict:
    """The acoustic measurements reported alongside every recipe result.

    Chosen so a reader can see *how* a state differs rather than only that it
    does, and so an equivalence comparison has something meaningful to check
    when sample-level hashes are not portable across DSP library versions.
    """
    return {
        "vocal_rms_db": m.rms_db(vocal),
        "vocal_lufs": m.loudness_lufs(vocal, sr),
        "vocal_crest_db": m.crest_factor_db(vocal),
        "vocal_clip_fraction": m.clip_fraction(vocal),
        "vocal_peak": float(np.max(np.abs(vocal))),
        "vocal_low_mid_db": m.band_energy_db(vocal, sr, 150, 600),
        "vocal_body_db": m.band_energy_db(vocal, sr, 100, 300),
        "vocal_presence_db": m.band_energy_db(vocal, sr, 2000, 5000),
        "vocal_air_db": m.band_energy_db(vocal, sr, 10000, 16000),
        "vocal_tail_db": m.reverb_tail_ratio_db(vocal, sr),
        "backing_rms_db": m.rms_db(backing),
        "backing_lufs": m.loudness_lufs(backing, sr),
        "contribution_db": m.vocal_contribution_db(vocal, backing),
    }


def apply_recipe(
    issue: str,
    recipe: str,
    severity: str,
    vocal: np.ndarray,
    backing: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    measure_result: bool = True,
    **kwargs,
) -> RecipeResult:
    """Render one state, and report whether it is admissible.

    The single entry point. Eligibility, the degradation, the loudness policy,
    and the acceptance rules all happen inside this call, because that is how
    the research implementation organizes them.

    Args:
        issue: one of the 11 issue labels.
        recipe: one of that issue's recipes.
        severity: `"mild"`, `"medium"`, or `"severe"`.
        vocal: float32 mono at `sample_rate`.
        backing: float32 mono at `sample_rate`, the sum of non-vocal sources.
        sample_rate: 44.1 kHz for the submitted curriculum.
        measure_result: compute the acoustic measurements. Several involve
            filtering, so turn it off for a bulk render that does not need them.
        **kwargs: recipe-specific. `seed` for the four recipes that sample a
            parameter, `stems` for `masking_static`, `dry_vocal` for
            `too_dry_dereverb`.

    Returns:
        A `RecipeResult`. Check `.eligible` before adding the state to a corpus;
        a rejected result still carries audio, for inspection only.

    Raises:
        KeyError: for an unknown issue, recipe, or severity.
        ValueError: for empty or mismatched audio.
    """
    iss.require_issue(issue)
    iss.require_severity(severity)
    if recipe not in REGISTRY[issue]:
        raise KeyError(
            f"{recipe!r} does not realize {issue!r}; its recipes are "
            f"{', '.join(REGISTRY[issue])}")

    vocal = np.asarray(vocal, dtype=np.float32).reshape(-1)
    backing = np.asarray(backing, dtype=np.float32).reshape(-1)
    if vocal.size == 0 or backing.size == 0:
        raise ValueError("vocal and backing must both be non-empty")

    vocal_out, backing_out, eligible, reason = REGISTRY[issue][recipe](
        vocal, backing, sample_rate, severity, **kwargs)

    vocal_out = np.asarray(vocal_out, dtype=np.float32)
    backing_out = np.asarray(backing_out, dtype=np.float32)

    # A state carrying NaN or Inf is never admissible, whatever the recipe
    # concluded: it cannot be encoded, let alone heard.
    if not (np.all(np.isfinite(vocal_out)) and np.all(np.isfinite(backing_out))):
        eligible = False
        reason = "output contains NaN or Inf"

    return RecipeResult(
        issue=issue, recipe=recipe, severity=severity,
        vocal=vocal_out, backing=backing_out,
        eligible=bool(eligible), reason=reason,
        parameters=dict(PARAMETERS.get(recipe, {}).get(severity, {})),
        measurements=(measure(vocal_out, backing_out, sample_rate)
                      if measure_result else {}),
    )


__all__ = [
    "SAMPLE_RATE", "RecipeResult", "REGISTRY", "PARAMETERS",
    "NO_LOUDNESS_TRIM",
    "apply_recipe", "recipes_for", "all_recipes", "issue_of",
    "trims_loudness", "measure", "select_competing_stem", "dereverb_blend",
]

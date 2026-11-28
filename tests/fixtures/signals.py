"""Synthetic, redistributable fixture signals.

Every equivalence and unit test in this repository runs on audio generated
here. Nothing is sampled from MedleyDB, MoisesDB, or MUSDB18-HQ: those corpora
are CC BY-NC-SA, and ShareAlike constrains redistributing derived audio, so no
fixture in this repository may come from them.

The generators are deterministic: `numpy.random.default_rng` guarantees a
stable bit stream for a given seed, so the same call produces the same samples
on any machine and any supported NumPy version. That is what lets the golden
manifest pin each fixture by SHA-256 of its raw float32 bytes instead of
committing megabytes of waveform.

Fixtures are 4 seconds rather than the curriculum's 10, which is long enough
for integrated LUFS gating, the 1.5 s fader time constant, and the band
envelope correlations that `masking_static` and `muddy_clash` gate on.
"""

from __future__ import annotations

import hashlib

import numpy as np

SR = 44_100
DURATION_S = 4.0
N = int(SR * DURATION_S)

# Peak of the summed backing. Chosen so a +6 dB push on the fixture vocal
# leaves the blend clean while +10.5 dB clips it, which is the boundary
# `too_loud_level` and `too_loud_level_clipped` split on.
BACKING_PEAK = 0.28


# ── primitives ──────────────────────────────────────────────────────────────

def _t() -> np.ndarray:
    return np.arange(N, dtype=np.float64) / SR


def _phrase_envelope(period_s: float = 0.9, duty: float = 0.66,
                     edge_s: float = 0.02) -> np.ndarray:
    """A sung-phrase gate: on for `duty` of each period, raised-cosine edges.

    Both the vocal and the backing generators are modulated by this same
    envelope. That is deliberate. `muddy_clash` and `masking_static` reject a
    pair whose band energies do not coincide in time, so a fixture built from
    independent noise could never exercise their accepting branch.
    """
    t = _t()
    phase = (t % period_s) / period_s
    gate = (phase < duty).astype(np.float64)
    edge = max(1, int(SR * edge_s))
    win = np.hanning(2 * edge + 1)
    win = win / win.sum()
    return np.convolve(gate, win, mode="same")


def _harmonics(f0: float, weights, vibrato_hz: float = 5.0,
               vibrato_cents: float = 25.0) -> np.ndarray:
    """Additive harmonic stack with vibrato, as a stand-in for a sung vowel."""
    t = _t()
    dev = (vibrato_cents / 1200.0) * np.sin(2 * np.pi * vibrato_hz * t)
    phase = 2 * np.pi * f0 * np.cumsum(2.0 ** dev) / SR
    out = np.zeros(N, dtype=np.float64)
    for k, w in enumerate(weights, start=1):
        out += w * np.sin(k * phase)
    return out


def _bandnoise(rng: np.random.Generator, lo: float, hi: float) -> np.ndarray:
    """White noise shaped to [lo, hi] by a zero-phase FFT brick wall.

    An FFT mask rather than an IIR filter, so the result depends only on NumPy
    and never on a SciPy filter-design version.
    """
    x = rng.standard_normal(N)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    spec[(freqs < lo) | (freqs > hi)] = 0.0
    return np.fft.irfft(spec, n=N)


def _norm(x: np.ndarray, peak: float) -> np.ndarray:
    m = float(np.max(np.abs(x)))
    if m < 1e-12:
        return np.zeros(N, dtype=np.float32)
    return (x / m * peak).astype(np.float32)


# ── vocals ──────────────────────────────────────────────────────────────────

def vocal_full() -> np.ndarray:
    """The default fixture vocal: body, presence, air, and sibilant bursts.

    Built to satisfy every eligibility check that inspects the vocal alone, so
    this is the fixture a recipe's accepting branch is tested on. Peak sits at
    0.42 so a +6 dB level push stays clean while +10.5 dB clips, which is what
    separates `too_loud_level` from `too_loud_level_clipped`.
    """
    rng = np.random.default_rng(11)
    env = _phrase_envelope()
    body = _harmonics(196.0, [1.0, 0.55, 0.32, 0.20, 0.13, 0.09, 0.06, 0.04])
    presence = 0.22 * _bandnoise(rng, 1800, 5200)
    air = 0.09 * _bandnoise(rng, 8000, 17000)
    voiced = (body + presence + air) * env

    # Sibilant bursts: short 4-12 kHz events between phrases. This is what
    # `harsh_sibilance` triggers on, and the 95th-percentile band threshold it
    # computes has to sit below these peaks for the expander to engage.
    sib = np.zeros(N, dtype=np.float64)
    hiss = _bandnoise(rng, 4000, 12000)
    for start_s in (0.58, 1.48, 2.38, 3.28):
        a = int(start_s * SR)
        b = min(N, a + int(0.07 * SR))
        if a >= b:
            continue
        sib[a:b] += 0.75 * hiss[a:b] * np.hanning(b - a)
    return _norm(voiced + sib, 0.42)


def vocal_dark() -> np.ndarray:
    """Band-limited vocal: no air, no sibilance.

    The ineligible fixture for `dull_air` (nothing above 10 kHz worth cutting)
    and for `harsh_sibilance` (no detectable sibilant content).
    """
    rng = np.random.default_rng(23)
    env = _phrase_envelope()
    body = _harmonics(174.6, [1.0, 0.5, 0.25, 0.12, 0.05])
    low_pres = 0.10 * _bandnoise(rng, 600, 2200)
    return _norm((body + low_pres) * env, 0.40)


def vocal_boxy() -> np.ndarray:
    """Vocal with an already-elevated 100-300 Hz zone.

    The ineligible fixture for `thin_body_deficit`, whose gate refuses to cut
    a zone that is already boxy: doing so reads as removing mud rather than
    creating thinness.
    """
    rng = np.random.default_rng(37)
    env = _phrase_envelope()
    boom = _harmonics(110.0, [1.0, 0.9, 0.3, 0.1])
    pres = 0.04 * _bandnoise(rng, 1500, 4000)
    return _norm((boom + pres) * env, 0.40)


def vocal_bright_thin() -> np.ndarray:
    """Vocal with almost no low-mid body, dominated by presence and air.

    The ineligible fixture for `muddy_tone` (lacks natural 150-600 Hz energy)
    and the `lacks_energy` branch of `thin_body_deficit`.
    """
    rng = np.random.default_rng(41)
    env = _phrase_envelope()
    pres = _bandnoise(rng, 2000, 6000)
    air = 0.6 * _bandnoise(rng, 8000, 16000)
    return _norm((pres + air) * env, 0.40)


def vocal_mid_body() -> np.ndarray:
    """Vocal with moderate, cuttable low-mid body.

    The eligible fixture for `thin_body_deficit`, which accepts only a
    100-300 Hz zone that is neither already elevated (`vocal_full`, whose own
    fundamental sits in that band) nor effectively absent
    (`vocal_bright_thin`). A 260 Hz fundamental puts only one partial in the
    band, which lands the zone between the two gates.
    """
    rng = np.random.default_rng(29)
    env = _phrase_envelope()
    body = _harmonics(260.0, [0.5, 1.0, 0.8, 0.6, 0.4, 0.3, 0.2])
    presence = 0.25 * _bandnoise(rng, 1500, 5000)
    air = 0.08 * _bandnoise(rng, 8000, 15000)
    return _norm((body + presence + air) * env, 0.40)


def vocal_peaky_3k() -> np.ndarray:
    """Vocal dominated by a narrow 2.5-3 kHz resonance.

    The ineligible fixture for `thin_presence_tilt`, whose gate refuses to add
    presence to a source that already has an extreme peak there.
    """
    rng = np.random.default_rng(31)
    env = _phrase_envelope()
    body = 0.05 * _harmonics(200.0, [1.0, 0.4, 0.2])
    peak = _bandnoise(rng, 2500, 3000)
    return _norm((body + peak) * env, 0.40)


def vocal_flat() -> np.ndarray:
    """Vocal already squashed to a crest factor below 2.0.

    The ineligible fixture for both compression recipes, whose gate refuses a
    source with no natural dynamic range left to flatten.
    """
    v = vocal_full().astype(np.float64)
    # Hard-limit to a near-square envelope: sign-preserving compression toward
    # a constant magnitude drives peak/RMS down past the 2.0 gate.
    out = np.sign(v) * np.abs(v) ** 0.08
    return _norm(out, 0.40)


def vocal_dynamic() -> np.ndarray:
    """Vocal with a wide crest factor: soft phrases and hard transients.

    The eligible fixture for `over_compressed`, whose compressor solves to a
    peak-to-RMS ceiling of 16/13/10 dB. `vocal_full` sits at about 8 dB crest,
    already under even the severe ceiling, so the limiter returns early there
    and the recipe applies makeup gain only. This fixture exceeds all three
    ceilings, so the compression actually engages at every severity.
    """
    rng = np.random.default_rng(17)
    t = _t()
    body = _harmonics(196.0, [1.0, 0.55, 0.32, 0.20, 0.13, 0.09])
    presence = 0.18 * _bandnoise(rng, 1800, 5200)
    voiced = body + presence

    # Phrases at widely different levels, so the quiet ones sit far below the
    # peaks instead of being gated to the same loudness.
    env = np.zeros(N, dtype=np.float64)
    for i, (start_s, dur_s, level) in enumerate([
            (0.05, 0.55, 0.22), (0.80, 0.50, 1.00), (1.55, 0.60, 0.16),
            (2.35, 0.45, 0.85), (3.05, 0.65, 0.30)]):
        a, b = int(start_s * SR), int(min(N, (start_s + dur_s) * SR))
        if a >= b:
            continue
        env[a:b] = level * np.hanning(b - a)

    # Short consonant transients, which is where the peaks come from.
    spikes = np.zeros(N, dtype=np.float64)
    click = _bandnoise(rng, 1500, 12000)
    for start_s in (0.07, 0.82, 1.57, 2.37, 3.07):
        a = int(start_s * SR)
        b = min(N, a + int(0.012 * SR))
        if a >= b:
            continue
        spikes[a:b] += 2.2 * click[a:b] * np.hanning(b - a)

    return _norm(voiced * env + spikes, 0.40)


def vocal_reverberant() -> np.ndarray:
    """`vocal_full` with a synthetic exponential tail added.

    Paired with `vocal_full` as the dry reference, this is the eligible fixture
    for `too_dry_dereverb`: the dry signal genuinely differs from the source,
    which is exactly the condition the recipe's own gate measures.
    """
    rng = np.random.default_rng(53)
    dry = vocal_full().astype(np.float64)
    ir_len = int(0.45 * SR)
    ir = rng.standard_normal(ir_len) * np.exp(-np.arange(ir_len) / (0.11 * SR))
    ir[0] = 0.0
    wet = np.convolve(dry, ir, mode="full")[:N]
    wet_peak = float(np.max(np.abs(wet)))
    if wet_peak > 1e-12:
        wet = wet / wet_peak * float(np.max(np.abs(dry)))
    return _norm(dry + 0.55 * wet, 0.42)


# ── backing ─────────────────────────────────────────────────────────────────

def backing_full() -> np.ndarray:
    """Dense broadband backing, phrase-coincident with the vocal.

    Equals the sum of `backing_stems()`, so a recipe that reconstructs the
    backing from its stems sees the same signal either way.
    """
    stems = backing_stems()
    acc = np.zeros(N, dtype=np.float64)
    for s in stems.values():
        acc += s.astype(np.float64)
    return acc.astype(np.float32)


def backing_stems() -> dict:
    """Three individually-addressable backing stems.

    `masking_static` boosts one real competing stem rather than the whole
    backing, so it needs per-stem audio. `guitar` carries concentrated energy
    around 2 kHz, where `vocal_full`'s measured presence peak lands, which is
    what lets it win the correspondence gate; `bass`, `keys`, and `drums` are
    present so the audibility gate has a genuine "rest of the mix" to measure
    against. `keys` additionally dominates the 200-500 Hz band, which is what
    `muddy_clash`'s mute test needs in order to register real interference
    there.
    """
    rng = np.random.default_rng(67)
    env = _phrase_envelope()

    bass = _harmonics(82.4, [1.0, 0.6, 0.25, 0.08], vibrato_cents=0.0)
    bass = _norm(bass * (0.55 + 0.45 * env), 0.30)

    keys = (_harmonics(220.0, [1.0, 0.9, 0.7, 0.2, 0.05], vibrato_cents=0.0)
            + 0.8 * _bandnoise(rng, 220, 480))
    keys = _norm(keys * env, 0.42)

    guitar = (_harmonics(329.6, [0.3, 0.5, 0.8, 1.0, 0.7, 0.4])
              + 0.5 * _bandnoise(rng, 1500, 2600))
    guitar = _norm(guitar * env, 0.26)

    drums = np.zeros(N, dtype=np.float64)
    click = _bandnoise(rng, 200, 9000)
    step = int(0.25 * SR)
    for a in range(0, N, step):
        b = min(N, a + int(0.05 * SR))
        if a >= b:
            continue
        drums[a:b] += click[a:b] * np.exp(-np.arange(b - a) / (0.012 * SR))
    drums = _norm(drums, 0.22)

    stems = {"bass": bass, "keys": keys, "guitar": guitar, "drums": drums}

    # Scale every stem by one shared factor so their sum peaks at
    # BACKING_PEAK. The level matters: `too_loud_level` accepts a push only
    # while the vocal-plus-backing blend stays clean, and `masking_static`
    # rejects a boosted stem whose bed or blend clips. Scaling jointly keeps
    # `backing_full() == sum(backing_stems())` exactly true, which is what
    # lets the summed and per-stem recipes see the same backing.
    acc = np.zeros(N, dtype=np.float64)
    for s in stems.values():
        acc += s.astype(np.float64)
    peak = float(np.max(np.abs(acc)))
    scale = BACKING_PEAK / peak if peak > 1e-12 else 1.0
    return {k: (v.astype(np.float64) * scale).astype(np.float32)
            for k, v in stems.items()}


def backing_quiet() -> np.ndarray:
    """Backing more than 20 dB below the vocal.

    The ineligible fixture for `under_compressed_fader`, whose gate refuses a
    clip with no real band behind the vocal.
    """
    return (backing_full() * 10.0 ** (-32.0 / 20.0)).astype(np.float32)


def backing_near_silent() -> np.ndarray:
    """Backing far below the vocal, effectively an unaccompanied clip.

    The ineligible fixture for `too_quiet_level`: with nothing to be quiet
    against, the solver drives the attenuation past the vocal's own noise
    floor and the recipe refuses the state.
    """
    return (backing_full() * 10.0 ** (-78.0 / 20.0)).astype(np.float32)


def backing_sparse() -> np.ndarray:
    """High-passed backing with nothing in the 200-500 Hz clash zone.

    The ineligible fixture for `muddy_clash`, which needs real band content
    there to be clashed with.
    """
    rng = np.random.default_rng(71)
    env = _phrase_envelope()
    hi = _bandnoise(rng, 6000, 16000)
    return _norm(hi * env, 0.25)


def backing_incoherent() -> np.ndarray:
    """Dense backing whose envelope does not follow the vocal's phrases.

    The ineligible fixture for the temporal-coincidence gates in `muddy_clash`
    and `masking_static`: the band energy is present, but never at the same
    time as the vocal's.
    """
    rng = np.random.default_rng(79)
    # Inverted phrase gate: energy only in the gaps between vocal phrases.
    env = 1.0 - _phrase_envelope()
    wide = _bandnoise(rng, 120, 6000)
    return _norm(wide * env, 0.30)


def backing_lowmid() -> np.ndarray:
    """Backing dominated by the 200-500 Hz clash zone, for `muddy_clash`.

    `muddy_clash` accepts only when muting the backing's 200-500 Hz content
    measurably changes the blend's energy there, so the backing's level in that
    band has to rival the vocal's. `backing_full()` cannot be raised that far
    without clipping the `too_loud_level` blend, so the clash recipe gets its
    own backing. `muddy_clash` applies no clipping gate of its own, which is
    why a hotter fixture is safe here.
    """
    rng = np.random.default_rng(113)
    env = _phrase_envelope()
    x = (_bandnoise(rng, 180, 520)
         + 0.4 * _harmonics(220.0, [1.0, 0.9, 0.7, 0.2], vibrato_cents=0.0)
         + 0.25 * _bandnoise(rng, 520, 4000))
    return _norm(x * env, 0.60)


# ── masking backing ─────────────────────────────────────────────────────────

MASKING_PEAK = 0.55


def masking_stems() -> dict:
    """A denser, noise-dominated stem set, for `masking_static` only.

    `masking_static`'s mute test accepts a state only when removing the
    backing's 150-5000 Hz content measurably changes the blend's energy there,
    which needs the backing's in-band level within a couple of dB of the
    vocal's. `backing_stems()` cannot be raised that far without clipping the
    blend and so breaking `too_loud_level`'s accepting branch, so masking gets
    its own backing. Noise-dominated content carries a much higher RMS for the
    same peak than a harmonic stack, which is what buys the in-band level
    without the headroom cost.
    """
    rng = np.random.default_rng(101)
    env = _phrase_envelope()

    keys = (_bandnoise(rng, 200, 1200)
            + 0.3 * _harmonics(220.0, [1.0, 0.8, 0.6, 0.2], vibrato_cents=0.0))
    keys = _norm(keys * env, 0.45)

    guitar = (1.0 * _bandnoise(rng, 1500, 2600)
              + 0.4 * _harmonics(329.6, [0.3, 0.6, 1.0, 0.6]))
    guitar = _norm(guitar * env, 0.50)

    drums = np.zeros(N, dtype=np.float64)
    click = _bandnoise(rng, 200, 9000)
    step = int(0.25 * SR)
    for a in range(0, N, step):
        b = min(N, a + int(0.06 * SR))
        if a >= b:
            continue
        drums[a:b] += click[a:b] * np.exp(-np.arange(b - a) / (0.02 * SR))
    drums = _norm(drums, 0.35)

    stems = {"keys": keys, "guitar": guitar, "drums": drums}
    acc = np.zeros(N, dtype=np.float64)
    for s in stems.values():
        acc += s.astype(np.float64)
    peak = float(np.max(np.abs(acc)))
    scale = MASKING_PEAK / peak if peak > 1e-12 else 1.0
    return {k: (v.astype(np.float64) * scale).astype(np.float32)
            for k, v in stems.items()}


def masking_stems_quiet_competitor() -> dict:
    """`masking_stems()` with the winning stem pulled 30 dB down.

    The competing stem is still the one that corresponds to the vocal's
    measured presence peak, but boosting something this quiet cannot elevate
    the backing enough to mask anything, so the mute test refuses the state.
    """
    return {k: (v * 10.0 ** (-30.0 / 20.0)).astype(np.float32)
            if k == "keys" else v
            for k, v in masking_stems().items()}


def sum_stems(stems: dict) -> np.ndarray:
    """The backing a stem set adds up to."""
    if not stems:
        return np.zeros(N, dtype=np.float32)
    acc = np.zeros(N, dtype=np.float64)
    for s in stems.values():
        acc += np.asarray(s, dtype=np.float64)
    return acc.astype(np.float32)


# ── registry and hashing ────────────────────────────────────────────────────

GENERATORS = {
    "vocal_full": vocal_full,
    "vocal_dark": vocal_dark,
    "vocal_boxy": vocal_boxy,
    "vocal_bright_thin": vocal_bright_thin,
    "vocal_mid_body": vocal_mid_body,
    "vocal_peaky_3k": vocal_peaky_3k,
    "vocal_dynamic": vocal_dynamic,
    "vocal_flat": vocal_flat,
    "vocal_reverberant": vocal_reverberant,
    "backing_full": backing_full,
    "backing_lowmid": backing_lowmid,
    "backing_quiet": backing_quiet,
    "backing_near_silent": backing_near_silent,
    "backing_sparse": backing_sparse,
    "backing_incoherent": backing_incoherent,
}


def signal(name: str) -> np.ndarray:
    """One fixture signal by name, as float32 mono at 44.1 kHz."""
    if name in GENERATORS:
        return GENERATORS[name]()
    raise KeyError(f"unknown fixture signal {name!r}; "
                   f"known: {sorted(GENERATORS)}")


def sha256(x: np.ndarray) -> str:
    """SHA-256 over an array's raw float32 bytes, C-contiguous."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()


STEM_SETS = {
    "backing_stems": backing_stems,
    "masking_stems": masking_stems,
    "masking_stems_quiet_competitor": masking_stems_quiet_competitor,
}


def stem_set(name: str) -> dict:
    """One per-stem backing set by name."""
    if name == "none":
        return {}
    if name in STEM_SETS:
        return STEM_SETS[name]()
    raise KeyError(f"unknown stem set {name!r}; known: {sorted(STEM_SETS)}")


def fixture_hashes() -> dict:
    """{name: sha256} for every fixture signal and stem, for the manifest."""
    out = {name: sha256(fn()) for name, fn in sorted(GENERATORS.items())}
    for set_name, fn in sorted(STEM_SETS.items()):
        for stem, audio in sorted(fn().items()):
            out[f"{set_name}/{stem}"] = sha256(audio)
    return out

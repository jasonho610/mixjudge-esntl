"""Signal-processing primitives the recipes are built from.

Extracted from the research implementation's `mixstate/dsp/eq.py`. Every
filter, every bisection bound, and every reverb table entry is reproduced
exactly: these primitives are what the released checkpoint's training audio was
rendered with.

**This module requires pedalboard, which is GPL-3.0.** It is the only part of
`mixjudge` that does, and the dependency is not substitutable: replacing
pedalboard's EQ, limiter, and reverb with SciPy equivalents would change the
rendered audio, and therefore change what the curriculum teaches. See NOTICE.

Three of these are not what their names might suggest, and the reasons are
recorded with them: `compressor` solves for a measured crest factor rather than
trusting a threshold knob, `expander_band` multiplies a crossover branch rather
than adding a filtered copy, and `reverb` maps a decay time through a measured
lookup table rather than a formula.
"""

from __future__ import annotations

import numpy as np
import pedalboard as pb
from scipy import signal as sig

from mixjudge.curriculum.measurements import band_envelope


# ── gain and equalization ───────────────────────────────────────────────────

def apply_gain_db(x: np.ndarray, sr: int, gain_db: float) -> np.ndarray:
    """Plain gain."""
    g = pb.Gain(gain_db=float(gain_db))
    return g(x.astype(np.float32), sr).astype(np.float32)


def peaking_eq(x: np.ndarray, sr: int, freq: float, gain_db: float,
               q: float = 1.0) -> np.ndarray:
    """Peaking bell filter."""
    f = pb.PeakFilter(cutoff_frequency_hz=float(freq), gain_db=float(gain_db),
                      q=float(q))
    return f(x.astype(np.float32), sr).astype(np.float32)


def shelf_eq(x: np.ndarray, sr: int, freq: float, gain_db: float,
             kind: str = "high",
             q: float = 0.7071067811865476) -> np.ndarray:
    """High or low shelf. Default Q is 1/sqrt(2), the Butterworth value."""
    cls = pb.HighShelfFilter if kind == "high" else pb.LowShelfFilter
    f = cls(cutoff_frequency_hz=float(freq), gain_db=float(gain_db),
            q=float(q))
    return f(x.astype(np.float32), sr).astype(np.float32)


def low_pass(x: np.ndarray, sr: int, freq: float) -> np.ndarray:
    """Gentle single-pole (6 dB/octave) low-pass."""
    f = pb.LowpassFilter(cutoff_frequency_hz=float(freq))
    return f(x.astype(np.float32), sr).astype(np.float32)


# ── dynamics ────────────────────────────────────────────────────────────────

def _crest_db(y: np.ndarray, eps: float = 1e-12) -> float:
    """Plain peak/RMS crest factor in dB — the quantity `compressor` solves."""
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2)) + eps
    peak = np.max(np.abs(y)) + eps
    return float(20 * np.log10(peak / rms))


def compressor(x: np.ndarray, sr: int, ceiling_over_rms_db: float,
               release_ms: float = 80,
               makeup_db: float = 0.0) -> np.ndarray:
    """Lookahead peak limiter parametrized by a target peak-to-RMS ceiling.

    Wraps a limiter, but **not** via an analytic mapping from
    `ceiling_over_rms_db` to a threshold. The limiter is not gain-transparent
    even when barely engaged — empirically, its threshold acts as an input-drive
    control ahead of an internal two-compressor-plus-hard-clip chain, not as a
    literal output ceiling. So this bisection-searches the threshold until the
    **measured** output crest factor equals the target, guaranteeing the shape
    property by construction instead of by trusting the knob to be linear.

    Two earlier hand-rolled designs were verified broken before this one:
    an envelope follower that under-reacted at severe severity, and a
    ratio/threshold scheme that made crest factor non-monotonic in severity.

    The output is releveled to the input's own RMS after solving, because the
    limiter reshapes overall level as a side effect unrelated to the
    crest-factor shape this function's contract is about.
    """
    x = x.astype(np.float32)
    natural_crest = _crest_db(x)
    if natural_crest <= ceiling_over_rms_db:
        return (x * (10 ** (makeup_db / 20))).astype(np.float32)

    def _measure(threshold_db: float):
        lim = pb.Limiter(threshold_db=float(threshold_db),
                         release_ms=float(release_ms))
        y = lim(x, sr)
        return y, _crest_db(y)

    lo, hi = -80.0, 24.0
    y_lo, c_lo = _measure(lo)
    y_hi, c_hi = _measure(hi)

    if c_lo >= ceiling_over_rms_db:
        y = y_lo
    else:
        y = y_hi
        for _ in range(25):
            mid = (lo + hi) / 2
            y_mid, c_mid = _measure(mid)
            if c_mid < ceiling_over_rms_db:
                lo = mid
            else:
                hi = mid
                y = y_mid

    y_rms = np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12
    x_rms = np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    y = y * (x_rms / y_rms)

    out = y * (10 ** (makeup_db / 20))
    return out.astype(np.float32)


def duck_band(source: np.ndarray, trigger: np.ndarray, sr: int,
              depth_frac: float, attack_ms: float = 20,
              release_ms: float = 150) -> np.ndarray:
    """Reduce `source` by `depth_frac` while `trigger`'s envelope is active.

    Models what a well-managed reverb send — ducked under the dry signal —
    looks like, which is what `too_wet_timing` removes at higher severities.
    """
    win = max(1, int(sr * 0.02))
    env = np.sqrt(sig.convolve(trigger.astype(np.float64) ** 2,
                               np.ones(win) / win, mode="same") + 1e-12)
    thresh = np.percentile(env, 50)
    active = np.clip((env - thresh) / (thresh + 1e-9), 0, 1)

    a_att = np.exp(-1.0 / (sr * attack_ms / 1000))
    a_rel = np.exp(-1.0 / (sr * release_ms / 1000))
    smoothed = np.zeros_like(active)
    prev = 0.0
    for i, g in enumerate(active):
        a = a_att if g > prev else a_rel
        prev = a * prev + (1 - a) * g
        smoothed[i] = prev

    gain = 1.0 - depth_frac * smoothed
    return (source * gain).astype(np.float32)


# ── crossover and band-triggered boost ──────────────────────────────────────

def _lr4_sos(freq: float, sr: int, btype: str) -> np.ndarray:
    """One Linkwitz-Riley 4th-order section: two cascaded 2nd-order
    Butterworths at the same corner, as a single SOS cascade."""
    sos = sig.butter(2, freq, btype=btype, fs=sr, output="sos")
    return np.vstack([sos, sos])


def lr4_split3(x: np.ndarray, sr: int, lo: float, hi: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal LR4 (24 dB/oct) three-way split into (low, band, high).

    The three branches sum back to the input allpass-flat — phase-shifted but
    magnitude-flat. The low branch is passed through the upper crossover's
    allpass explicitly so it stays phase-compatible with the other two near
    that edge.
    """
    lp_lo = _lr4_sos(lo, sr, "low")
    hp_lo = _lr4_sos(lo, sr, "high")
    lp_hi = _lr4_sos(hi, sr, "low")
    hp_hi = _lr4_sos(hi, sr, "high")
    low = sig.sosfilt(lp_lo, x)
    rest = sig.sosfilt(hp_lo, x)
    band = sig.sosfilt(lp_hi, rest)
    high = sig.sosfilt(hp_hi, rest)
    low = sig.sosfilt(lp_hi, low) + sig.sosfilt(hp_hi, low)
    return low.astype(np.float32), band.astype(np.float32), high.astype(np.float32)


def expander_band(x: np.ndarray, sr: int, lo: float, hi: float,
                  threshold_db: float, boost_db: float,
                  attack_ms: float = 5.0, release_ms: float = 30.0,
                  knee_db: float = 5.0) -> np.ndarray:
    """Boost [lo, hi] only while that band's own envelope exceeds a threshold.

    This is `harsh_sibilance`'s mechanism: the boost follows the sibilant
    bursts instead of lifting the whole band.

    The band is extracted by an LR4 three-way split and the gain multiplies the
    band **branch** in place, so the boost can never phase-cancel against the
    input's own band content. That matters: a previous zero-phase
    filter-and-add-a-copy approach measured spurious "boosts" as large as
    -4 dB through causal-copy phase cancellation. Fully causal — no `filtfilt`
    anywhere in the signal path.
    """
    env = band_envelope(x, sr, lo, hi, win_ms=10)
    env_db = 20 * np.log10(env + 1e-9)
    trigger = np.clip((env_db - threshold_db) / knee_db, 0, 1)

    a_att = np.exp(-1.0 / (sr * attack_ms / 1000))
    a_rel = np.exp(-1.0 / (sr * release_ms / 1000))
    smoothed = np.zeros_like(trigger)
    prev = 0.0
    for i, g in enumerate(trigger):
        a = a_att if g > prev else a_rel
        prev = a * prev + (1 - a) * g
        smoothed[i] = prev

    low, band_sig, high = lr4_split3(x, sr, lo, hi)
    band_out = band_sig * (1.0 + (10 ** (boost_db / 20) - 1.0) * smoothed)
    return (low + band_out + high).astype(np.float32)


# ── reverberation ───────────────────────────────────────────────────────────

# Only the Schroeder backend is wired. The research implementation's optional
# SoX backend needs a binary dependency nothing else here requires, and its
# RIR and FDN prototypes were never wired there either, having an unresolved
# non-monotonicity edge case.
_SCHROEDER_DAMPING = 0.3

# Measured room-size / RT60 correspondence for the reverb used, so a decay time
# in seconds can be requested directly. Interpolated, not fitted to a formula.
_SCHROEDER_ROOMS = np.array([
    0.0100, 0.0492, 0.0883, 0.1275, 0.1667, 0.2058, 0.2450, 0.2842,
    0.3233, 0.3625, 0.4017, 0.4408, 0.4800, 0.5192, 0.5583, 0.5975,
    0.6367, 0.6758, 0.7150, 0.7542, 0.7933, 0.8325, 0.8717, 0.9108,
    0.9500, 0.9570, 0.9640, 0.9710, 0.9780, 0.9850, 0.9920, 0.9990,
])
_SCHROEDER_RTS = np.array([
    0.510, 0.544, 0.578, 0.578, 0.612, 0.612, 0.680, 0.680,
    0.714, 0.748, 0.816, 0.850, 0.884, 0.952, 0.952, 1.054,
    1.156, 1.259, 1.361, 1.463, 1.701, 1.905, 2.177, 2.585,
    3.367, 3.537, 3.537, 3.980, 4.014, 4.150, 4.252, 5.136,
])


def _schroeder_room_size(decay_s: float) -> float:
    d = float(np.clip(decay_s, _SCHROEDER_RTS.min(), _SCHROEDER_RTS.max()))
    return float(np.interp(d, _SCHROEDER_RTS, _SCHROEDER_ROOMS))


def _apply_wet_shaping(wet: np.ndarray, sr: int, hp_hz: float,
                       metallic_shelf_db: float) -> np.ndarray:
    if hp_hz:
        sos = sig.butter(2, hp_hz, btype="high", fs=sr, output="sos")
        wet = sig.sosfilt(sos, wet).astype(np.float32)
    if metallic_shelf_db:
        wet = shelf_eq(wet, sr, 5000, metallic_shelf_db, kind="high")
    return wet.astype(np.float32)


def _apply_manual_predelay(wet: np.ndarray, sr: int,
                           predelay_ms: float) -> np.ndarray:
    if predelay_ms <= 0:
        return wet
    n = int(sr * predelay_ms / 1000)
    return np.concatenate(
        [np.zeros(n, dtype=np.float32), wet]).astype(np.float32)[: len(wet)]


def _finalize_mix(x: np.ndarray, wet: np.ndarray,
                  wet_mix: float) -> np.ndarray:
    n = min(len(x), len(wet))
    x, wet = x[:n], wet[:n]
    peak = np.max(np.abs(wet))
    if peak > 1e-9:
        wet = wet / peak * (np.max(np.abs(x)) + 1e-9)
    return ((1 - wet_mix) * x + wet_mix * wet).astype(np.float32)


def reverb(x: np.ndarray, sr: int, decay_s: float, wet_mix: float,
           predelay_ms: float = 0.0, hp_hz: float = 0.0,
           metallic_shelf_db: float = 0.0, seed: int = 0,
           backend: str = "schroeder") -> np.ndarray:
    """Algorithmic reverb, parametrized by decay time and wet mix.

    `seed` is accepted for call-site compatibility with a retired
    IR-convolution reverb and is unused: this is deterministic.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if backend != "schroeder":
        raise ValueError(
            f"unknown backend {backend!r}; only 'schroeder' is wired")
    room = _schroeder_room_size(decay_s)
    rev = pb.Reverb(room_size=room, damping=_SCHROEDER_DAMPING, wet_level=1.0,
                    dry_level=0.0, width=1.0)
    wet = np.asarray(rev.process(x, sr), dtype=np.float32).reshape(-1)
    wet = _apply_wet_shaping(wet, sr, hp_hz, metallic_shelf_db)
    wet = _apply_manual_predelay(wet, sr, predelay_ms)
    return _finalize_mix(x, wet, wet_mix)


__all__ = [
    "apply_gain_db", "peaking_eq", "shelf_eq", "low_pass",
    "compressor", "duck_band",
    "lr4_split3", "expander_band",
    "reverb",
]

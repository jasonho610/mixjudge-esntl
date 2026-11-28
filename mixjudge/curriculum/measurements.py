"""Acoustic measurement primitives the recipes gate and verify themselves on.

Extracted from the research implementation's `mixstate/dsp/utils.py`. Every
constant, epsilon, and filter order here is reproduced exactly: these are the
quantities each recipe's eligibility checks and acceptance rules compare
against inline thresholds, so a changed epsilon changes which states enter the
curriculum.

`loudness_trim` is the reason most issues read as spectral or dynamic rather
than as a level change. It is **not** a global invariant: `too_loud`,
`too_quiet`, and `too_dry_dereverb` deliberately skip it, because for those
three the level or energy change *is* the fault.

Stereo measurements are deliberately absent. The curriculum is mono by design,
CLAP mono-averages its input before encoding, and stereo-width issues are
excluded — so a stereo primitive here would be dead code implying a capability
the model does not have.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy import signal as sig

#: Standard 1/3-octave band centres, 63 Hz to 16 kHz.
THIRD_OCTAVE_CENTRES = (
    63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
    630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
    4000, 5000, 6300, 8000, 10000, 12500, 16000,
)


# ── level ───────────────────────────────────────────────────────────────────

def rms_db(wav: np.ndarray) -> float:
    """RMS level in dBFS. Returns -120.0 for silence."""
    rms = np.sqrt(np.mean(wav.astype(np.float64) ** 2))
    if rms < 1e-10:
        return -120.0
    return float(20.0 * np.log10(rms))


def loudness_lufs(wav: np.ndarray, sr: int) -> float:
    """Integrated LUFS (ITU-R BS.1770-4). Returns -70.0 for silence or error.

    Failures are swallowed into -70.0 rather than raised: a clip too short or
    too quiet to gate is a clip the recipe should reject on its own terms, not
    an exception for the caller to interpret.
    """
    meter = pyln.Meter(int(sr))
    # pyloudnorm wants channels last.
    data = wav.T.astype(np.float64) if wav.ndim == 2 else wav.astype(np.float64)
    try:
        loudness = meter.integrated_loudness(data)
    except Exception:
        return -70.0
    return float(loudness) if np.isfinite(loudness) else -70.0


def peak_limit(wav: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """Scale down to `ceiling_db` dBFS if the peak exceeds it; else no-op."""
    ceiling = 10.0 ** (ceiling_db / 20.0)
    peak = float(np.max(np.abs(wav)))
    if peak <= ceiling:
        return wav
    return (wav * (ceiling / peak)).astype(wav.dtype)


def loudness_trim(
    degraded: np.ndarray, clean: np.ndarray, sr: int, tol_lu: float = 0.5
) -> tuple[np.ndarray, float, float]:
    """Scale `degraded` to match `clean`'s integrated LUFS.

    Returns `(trimmed, clean_lufs, trimmed_lufs)`.

    `tol_lu` is **not enforced** — there is no retry and no exclusion if the
    match misses it. The exact gain is computed, then `peak_limit` may clamp it
    to avoid clipping, which can leave the result further than `tol_lu` from
    the target. Callers get the achieved values back and may check the delta
    themselves; this function never raises and never drops a clip over it.
    """
    clean_lufs = loudness_lufs(clean, sr)
    degraded_lufs = loudness_lufs(degraded, sr)

    if not np.isfinite(clean_lufs) or not np.isfinite(degraded_lufs):
        return degraded.copy(), clean_lufs, degraded_lufs

    gain_db = clean_lufs - degraded_lufs
    gain_linear = 10.0 ** (gain_db / 20.0)
    trimmed = peak_limit(degraded * gain_linear)
    return trimmed, clean_lufs, loudness_lufs(trimmed, sr)


def vocal_contribution_db(vocal: np.ndarray, backing: np.ndarray) -> float:
    """How many dB the vocal adds to the mix over the backing alone.

    The quantity `too_quiet_level` solves its attenuation against. Note it is
    strictly positive for any non-silent vocal: adding signal to a backing can
    only raise the mix RMS, which is why that recipe's "underwater" threshold
    is a small positive number rather than zero.
    """
    n = min(len(vocal), len(backing))
    mix = vocal[:n] + backing[:n]
    return rms_db(mix) - rms_db(backing[:n])


# ── dynamics ────────────────────────────────────────────────────────────────

def crest_factor_db(wav: np.ndarray) -> float:
    """Peak-to-RMS ratio in dB. Returns 0.0 for silence."""
    peak = float(np.max(np.abs(wav)))
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms < 1e-10 or peak < 1e-10:
        return 0.0
    return float(20.0 * np.log10(peak / rms))


def random_fader_gain(wav: np.ndarray, sr: int, variance_db: float,
                      time_const_s: float = 1.0, seed: int = 0) -> np.ndarray:
    """A smooth, content-independent gain wobble — a hand riding the fader.

    Seeded white noise low-passed at `1 / time_const_s`, normalized to unit
    standard deviation, scaled to `variance_db`, and applied as a linear gain
    trajectory.

    Zero-phase `sosfiltfilt` is used deliberately: this is a synthetic control
    signal, not audio content, so there is no causality requirement. A padded
    draw is filtered and the margins discarded, because `sosfiltfilt` otherwise
    leaves a large edge transient at these low cutoffs.
    """
    x = np.asarray(wav, dtype=np.float32)
    n = len(x)
    tc = max(float(time_const_s), 1e-6)
    margin = max(1, int(sr * tc * 5))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n + 2 * margin).astype(np.float64)
    cutoff_hz = 1.0 / tc
    sos = sig.butter(2, cutoff_hz, btype="low", fs=sr, output="sos")
    smoothed_full = sig.sosfiltfilt(sos, noise)
    smoothed = smoothed_full[margin:margin + n]
    std = float(smoothed.std())
    if std > 1e-12:
        smoothed = smoothed / std
    gain_db_traj = smoothed * variance_db
    gain_lin = (10 ** (gain_db_traj / 20)).astype(np.float32)
    return (x * gain_lin).astype(np.float32)


# ── spectrum ────────────────────────────────────────────────────────────────

def band_energy_db(wav: np.ndarray, sr: int, lo_hz: float,
                   hi_hz: float) -> float:
    """Absolute RMS level in dB of `wav` band-limited to [lo_hz, hi_hz].

    The literal band level, not a proportion of the total — used wherever an
    absolute dB delta is the fault-relevant quantity.
    """
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    sos = sig.butter(4, [lo_hz, hi_hz], btype="band", fs=sr, output="sos")
    banded = sig.sosfilt(sos, mono.astype(np.float64))
    return rms_db(banded.astype(np.float32))


def band_energy_ratio_db(wav: np.ndarray, sr: int, lo_hz: float,
                         hi_hz: float) -> float:
    """Energy in [lo_hz, hi_hz] relative to total energy, in dB.

    Full-signal FFT, for frequency resolution. Distinct from `band_energy_db`,
    which gives the absolute level.
    """
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    n = len(mono)
    power = np.abs(np.fft.rfft(mono.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    band_power = power[mask].sum()
    total_power = power.sum()

    if total_power < 1e-20 or band_power < 1e-20:
        return -120.0
    return float(10.0 * np.log10(band_power / total_power))


def mute_band(wav: np.ndarray, sr: int, lo_hz: float,
              hi_hz: float) -> np.ndarray:
    """Zero out [lo_hz, hi_hz] by band-reject.

    Used for the mute tests: measure something with the band present and again
    with it gone, and compare. `muddy_clash` and `masking_static` both verify
    their own effect this way.
    """
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    sos = sig.butter(4, [lo_hz, hi_hz], btype="bandstop", fs=sr, output="sos")
    return sig.sosfilt(sos, mono.astype(np.float64)).astype(np.float32)


def band_envelope(wav: np.ndarray, sr: int, lo_hz: float, hi_hz: float,
                  win_ms: float = 20.0) -> np.ndarray:
    """Short-time RMS envelope of `wav` band-limited to [lo_hz, hi_hz].

    How the temporal-coincidence gates decide whether the vocal and the backing
    actually compete *at the same time* in a band, rather than merely both
    having energy there.
    """
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    sos = sig.butter(4, [lo_hz, hi_hz], btype="band", fs=sr, output="sos")
    banded = sig.sosfilt(sos, mono.astype(np.float64))
    win = max(1, int(sr * win_ms / 1000))
    env = np.sqrt(sig.convolve(banded ** 2, np.ones(win) / win, mode="same")
                  + 1e-12)
    return env.astype(np.float32)


def peak_band(wav: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    """Centre Hz of the highest-energy 1/3-octave band within [lo_hz, hi_hz].

    Steers an EQ centre to where the source actually has energy, instead of
    relying on a hardcoded per-source-type guess.
    """
    mono = wav.mean(axis=1) if wav.ndim == 2 else wav
    power = np.abs(np.fft.rfft(mono.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)

    centres = [fc for fc in THIRD_OCTAVE_CENTRES if lo_hz <= fc <= hi_hz]
    if not centres:
        return (lo_hz + hi_hz) / 2.0

    best_fc, best_e = centres[0], -1.0
    for fc in centres:
        band_lo = fc / 2 ** (1 / 6)
        band_hi = fc * 2 ** (1 / 6)
        e = float(power[(freqs >= band_lo) & (freqs <= band_hi)].sum())
        if e > best_e:
            best_e, best_fc = e, fc
    return float(best_fc)


def prominent_band(wav: np.ndarray, sr: int, lo_hz: float,
                   hi_hz: float) -> float:
    """Centre Hz of the band whose energy most exceeds its two neighbours'.

    A spectral *peak* rather than the absolute loudest band, which is closer to
    where an engineer would plant an EQ boost. Falls back to `peak_band` when
    fewer than three bands are in range.
    """
    mono = wav.mean(axis=1) if wav.ndim == 2 else wav
    power = np.abs(np.fft.rfft(mono.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)

    centres = [fc for fc in THIRD_OCTAVE_CENTRES if lo_hz <= fc <= hi_hz]
    if len(centres) < 3:
        return peak_band(wav, sr, lo_hz, hi_hz)

    energies = []
    for fc in centres:
        band_lo = fc / 2 ** (1 / 6)
        band_hi = fc * 2 ** (1 / 6)
        e = float(power[(freqs >= band_lo) & (freqs <= band_hi)].sum())
        energies.append(e)

    best_fc, best_prom = centres[1], float("-inf")
    for i in range(1, len(centres) - 1):
        neighbor_avg = (energies[i - 1] + energies[i + 1]) / 2.0 + 1e-20
        prom = energies[i] / neighbor_avg
        if prom > best_prom:
            best_prom, best_fc = prom, centres[i]
    return float(best_fc)


# ── reverberation ───────────────────────────────────────────────────────────

def reverb_tail_ratio_db(wav: np.ndarray, sr: int) -> float:
    """Energy in the last 30% of the signal relative to the total, in dB."""
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    n = len(mono)
    tail_start = int(0.7 * n)
    tail_energy = float(np.sum(mono[tail_start:].astype(np.float64) ** 2))
    total_energy = float(np.sum(mono.astype(np.float64) ** 2))
    if total_energy < 1e-20 or tail_energy < 1e-20:
        return -120.0
    return float(10.0 * np.log10(tail_energy / total_energy))


# ── safety ──────────────────────────────────────────────────────────────────

def clip_fraction(wav: np.ndarray, thresh: float = 1.0) -> float:
    """Fraction of samples with |x| > thresh."""
    return float(np.mean(np.abs(wav) > thresh))


def is_clipping(wav: np.ndarray, thresh: float = 1.0,
                max_frac: float = 0.001) -> bool:
    """Whether clipping is sustained enough to count.

    Only rejects frequent clipping, above 0.1% of samples. One stray peak
    somewhere in a whole clip is not audible clipping, and rejecting on it
    would discard states that are perfectly usable.
    """
    return clip_fraction(wav, thresh) > max_frac


__all__ = [
    "THIRD_OCTAVE_CENTRES",
    "rms_db", "loudness_lufs", "peak_limit", "loudness_trim",
    "vocal_contribution_db",
    "crest_factor_db", "random_fader_gain",
    "band_energy_db", "band_energy_ratio_db", "mute_band", "band_envelope",
    "peak_band", "prominent_band",
    "reverb_tail_ratio_db",
    "clip_fraction", "is_clipping",
]

"""Acoustic distance to a held-out professional version.

Paper, Section 4.3:

    We measure its acoustic distance D from each candidate using the absolute
    RMS-level difference plus the mean absolute log-energy difference across
    eight octave bands from 62 Hz to 16 kHz.

**This is a grading instrument, not a selection signal.** It is computed only
after a candidate has been chosen, and the professional version is never shown
to the model. Using it to select would be measuring the ruler against itself.

And approaching the professional version is not the same as being right. The
paper is explicit: it is "one realization rather than a uniquely best mix", so
a smaller D tests whether the learned issue evidence transfers beyond
synthesized curriculum states — not whether a mix is good.
"""

from __future__ import annotations

import numpy as np

#: The eight octave bands, 62 Hz to 16 kHz.
OCTAVE_BANDS = ((62, 125), (125, 250), (250, 500), (500, 1000),
                (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))

#: The sample rate the bands are resolved against.
SAMPLE_RATE = 44_100


def acoustic_distance(candidate: np.ndarray, professional: np.ndarray,
                      sample_rate: int = SAMPLE_RATE) -> float:
    """`D`: level difference plus mean band-energy difference, in dB.

        D = |ΔRMS_dB| + mean over 8 bands of |Δ band energy_dB|

    Both signals are truncated to the shorter length. Computed in float64
    throughout, with no filter design involved — only an FFT and sums — so it
    is portable across SciPy versions in a way the recipes are not.

    Returns:
        A non-negative distance in dB. Zero for identical signals.
    """
    n = min(len(candidate), len(professional))
    if n == 0:
        raise ValueError("cannot measure a distance over zero samples")
    a = np.asarray(candidate[:n], dtype=np.float64)
    b = np.asarray(professional[:n], dtype=np.float64)

    rms_a = 20 * np.log10(max(np.sqrt(np.mean(a ** 2)), 1e-9))
    rms_b = 20 * np.log10(max(np.sqrt(np.mean(b ** 2)), 1e-9))

    power_a = np.abs(np.fft.rfft(a)) ** 2
    power_b = np.abs(np.fft.rfft(b)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sample_rate)

    total = 0.0
    for lo, hi in OCTAVE_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        energy_a = 10 * np.log10(power_a[mask].sum() + 1e-12)
        energy_b = 10 * np.log10(power_b[mask].sum() + 1e-12)
        total += abs(energy_a - energy_b)

    return abs(rms_a - rms_b) + total / len(OCTAVE_BANDS)


def band_differences(candidate: np.ndarray, professional: np.ndarray,
                     sample_rate: int = SAMPLE_RATE) -> dict[str, float]:
    """Per-band signed differences, for seeing *where* a candidate differs.

    Diagnostic only — `acoustic_distance` is what the paper reports.
    """
    n = min(len(candidate), len(professional))
    a = np.asarray(candidate[:n], dtype=np.float64)
    b = np.asarray(professional[:n], dtype=np.float64)
    power_a = np.abs(np.fft.rfft(a)) ** 2
    power_b = np.abs(np.fft.rfft(b)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sample_rate)

    out = {}
    for lo, hi in OCTAVE_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out[f"{lo}-{hi}Hz"] = float(
            10 * np.log10(power_a[mask].sum() + 1e-12)
            - 10 * np.log10(power_b[mask].sum() + 1e-12))
    rms_a = 20 * np.log10(max(np.sqrt(np.mean(a ** 2)), 1e-9))
    rms_b = 20 * np.log10(max(np.sqrt(np.mean(b ** 2)), 1e-9))
    out["level"] = float(rms_a - rms_b)
    return out


__all__ = ["OCTAVE_BANDS", "SAMPLE_RATE", "acoustic_distance",
           "band_differences"]

"""Independent checks on a rendered state, and on the severity ladders.

A recipe's own acceptance rules decide whether a state expresses its issue.
These checks ask a different and narrower question: is the audio *well formed*
— finite, the right length, not silent, not clipped beyond the tolerance the
curriculum allows?

The distinction matters. A recipe can legitimately accept a state this module
flags, and in exactly one case it does: `too_loud_level_clipped` exists to
produce audible clipping, so `clipping` is expected there rather than a defect.
`state_problems` knows that and says so.

Nothing here is a second gate. `apply_recipe` already refuses a non-finite
result. This module is for a reader auditing a corpus, or for a test asserting
a property across every recipe rather than one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mixjudge.curriculum import measurements as m
from mixjudge.curriculum.recipes import (
    NO_LOUDNESS_TRIM, PARAMETERS, RecipeResult, all_recipes, issue_of,
)

#: Recipes whose fault *is* audible clipping, so clipping is not a defect.
DELIBERATE_CLIPPING = {"too_loud_level_clipped"}

#: A state quieter than this carries no judgeable content.
SILENCE_FLOOR_DB = -60.0


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a rendered state."""

    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}"


def state_problems(result: RecipeResult, sample_rate: int,
                   expected_samples: int | None = None) -> list[Problem]:
    """Every well-formedness problem with a rendered state.

    An empty list means the audio is usable — not that the state expresses its
    issue, which is what `result.eligible` reports.

    Args:
        result: what `apply_recipe` returned.
        sample_rate: the rate the state was rendered at.
        expected_samples: the input length, if the caller wants length
            preservation checked. Recipes do not resample or re-time, so a
            differing length is a defect.
    """
    problems: list[Problem] = []

    for name, audio in (("vocal", result.vocal), ("backing", result.backing)):
        if audio.size == 0:
            problems.append(Problem("empty", f"{name} has no samples"))
            continue
        if not np.all(np.isfinite(audio)):
            n_bad = int(np.sum(~np.isfinite(audio)))
            problems.append(Problem(
                "non_finite", f"{name} has {n_bad} NaN or Inf samples"))
        if audio.dtype != np.float32:
            problems.append(Problem(
                "dtype", f"{name} is {audio.dtype}, expected float32"))
        if expected_samples is not None and len(audio) != expected_samples:
            problems.append(Problem(
                "length", f"{name} has {len(audio)} samples, "
                          f"expected {expected_samples}"))
        if np.all(np.isfinite(audio)) and m.rms_db(audio) < SILENCE_FLOOR_DB:
            problems.append(Problem(
                "silence",
                f"{name} is {m.rms_db(audio):.1f} dBFS, below the "
                f"{SILENCE_FLOOR_DB:.0f} dBFS floor"))

    if result.recipe not in DELIBERATE_CLIPPING:
        n = min(len(result.vocal), len(result.backing))
        if n:
            blend = result.vocal[:n] + result.backing[:n]
            for name, audio in (("vocal", result.vocal), ("blend", blend)):
                if np.all(np.isfinite(audio)) and m.is_clipping(audio):
                    problems.append(Problem(
                        "clipping",
                        f"{name} clips {m.clip_fraction(audio) * 100:.2f}% of "
                        f"samples, above the 0.1% tolerance"))

    return problems


def is_well_formed(result: RecipeResult, sample_rate: int,
                   expected_samples: int | None = None) -> bool:
    """Whether a rendered state has no well-formedness problems."""
    return not state_problems(result, sample_rate, expected_samples)


# ── severity ladders ────────────────────────────────────────────────────────

#: Which parameter carries the severity, per recipe, and which way it should
#: move as severity increases. `+1` means the value grows with severity; `-1`
#: means it falls. Derived by reading each ladder, not guessed: a cut deepens
#: into a more negative number, while a boost or a blend ratio grows.
SEVERITY_PARAMETER = {
    "too_loud_level": ("gain_db", +1),
    "too_loud_level_clipped": ("gain_db", +1),
    "too_quiet_level": ("nominal_gain_db", -1),
    "muddy_tone": ("wet_ratio", +1),
    "muddy_clash": ("gain_db", +1),
    "thin_presence_tilt": ("wet_ratio", +1),
    "thin_body_deficit": ("gain_db", -1),
    "harsh_presence": ("gain_db", +1),
    "harsh_sibilance": ("boost_db", +1),
    "dull_air": ("gain_db", -1),
    "too_wet_quantity": ("wet_mix_range", +1),
    "too_wet_timing": ("duck_depth", -1),
    "too_dry_dereverb": ("dry_blend_ratio", +1),
    "too_dry_band_contrast": ("backing_wet_mix", +1),
    "over_compressed": ("crest_ceiling_db", -1),
    "over_compressed_parallel": ("parallel_mix", +1),
    "under_compressed_fader": ("variance_db", +1),
    "masking_static": ("stem_boost_db", +1),
}


def severity_ladder(recipe: str) -> list[float]:
    """The severity-carrying parameter's value at mild, medium, and severe.

    A range-valued parameter contributes its midpoint, so a ladder of ranges
    can still be compared as a ladder.
    """
    key, _direction = SEVERITY_PARAMETER[recipe]
    values = []
    for severity in ("mild", "medium", "severe"):
        value = PARAMETERS[recipe][severity][key]
        values.append(float(np.mean(value)) if isinstance(value, list)
                      else float(value))
    return values


def severity_is_ordered(recipe: str) -> bool:
    """Whether a recipe's severity parameter moves monotonically.

    Strictly monotonic in the declared direction. `too_wet_timing` is the one
    worth understanding: its severity is carried by *decreasing* ducking depth,
    because what degrades there is how badly the reverb send is managed, not
    how much reverb there is.
    """
    _key, direction = SEVERITY_PARAMETER[recipe]
    ladder = severity_ladder(recipe)
    steps = [b - a for a, b in zip(ladder, ladder[1:])]
    return all(step * direction > 0 for step in steps)


def ladder_report() -> list[dict]:
    """Every recipe's severity ladder, for inspection."""
    rows = []
    for recipe in all_recipes():
        key, direction = SEVERITY_PARAMETER[recipe]
        rows.append({
            "issue": issue_of(recipe),
            "recipe": recipe,
            "parameter": key,
            "direction": "increases" if direction > 0 else "decreases",
            "ladder": severity_ladder(recipe),
            "ordered": severity_is_ordered(recipe),
            "trims_loudness": recipe not in NO_LOUDNESS_TRIM,
        })
    return rows


__all__ = [
    "Problem", "DELIBERATE_CLIPPING", "SILENCE_FLOOR_DB",
    "SEVERITY_PARAMETER",
    "state_problems", "is_well_formed",
    "severity_ladder", "severity_is_ordered", "ladder_report",
]

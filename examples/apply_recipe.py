#!/usr/bin/env python3
"""Apply a degradation recipe and show its gates, parameters, and effect.

    python examples/apply_recipe.py
    python examples/apply_recipe.py --issue harsh --recipe harsh_sibilance
    python examples/apply_recipe.py --all
    python examples/apply_recipe.py --ladders
    python examples/apply_recipe.py --write out/          # render to WAV
    python examples/apply_recipe.py --smoke

Runs on the synthetic fixture signals, so it needs no corpus. Each fixture was
built to reach a specific recipe's accepting branch; `--all` picks the right one
per recipe and reports both the accepting and the rejecting cases.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
sys.path.insert(0, str(FIXTURES))

import signals  # noqa: E402

from mixjudge.curriculum import issues as iss  # noqa: E402
from mixjudge.curriculum import measurements as m  # noqa: E402
from mixjudge.curriculum import recipes as R  # noqa: E402
from mixjudge.curriculum import validation as V  # noqa: E402

SR = signals.SR

#: Which fixture pair reaches each recipe's accepting branch. The fixtures were
#: designed against the recipes' own gates, not the other way round.
ACCEPTING_INPUTS = {
    "muddy_clash": ("vocal_full", "backing_lowmid"),
    "thin_body_deficit": ("vocal_mid_body", "backing_full"),
    "over_compressed": ("vocal_dynamic", "backing_full"),
    "over_compressed_parallel": ("vocal_dynamic", "backing_full"),
    "too_dry_dereverb": ("vocal_reverberant", "backing_full"),
}

#: And which pair trips it, with the gate each one exercises.
REJECTING_INPUTS = {
    "too_loud_level": ("vocal_full", "backing_full", "severe"),
    "too_loud_level_clipped": ("vocal_full", "backing_full", "mild"),
    "too_quiet_level": ("vocal_full", "backing_near_silent", "medium"),
    "muddy_tone": ("vocal_bright_thin", "backing_full", "medium"),
    "muddy_clash": ("vocal_full", "backing_sparse", "medium"),
    "thin_presence_tilt": ("vocal_peaky_3k", "backing_full", "medium"),
    "thin_body_deficit": ("vocal_boxy", "backing_full", "medium"),
    "harsh_presence": ("vocal_dark", "backing_full", "medium"),
    "harsh_sibilance": ("vocal_dark", "backing_full", "medium"),
    "dull_air": ("vocal_dark", "backing_full", "medium"),
    "over_compressed": ("vocal_flat", "backing_full", "medium"),
    "over_compressed_parallel": ("vocal_flat", "backing_full", "medium"),
    "under_compressed_fader": ("vocal_full", "backing_quiet", "medium"),
}


def render(recipe: str, severity: str, vocal_name: str | None = None,
           backing_name: str | None = None, seed: int = 0) -> R.RecipeResult:
    """Apply one recipe, wiring up whatever extra inputs it needs."""
    issue = R.issue_of(recipe)
    default_v, default_b = ACCEPTING_INPUTS.get(recipe,
                                                ("vocal_full", "backing_full"))
    vocal_name = vocal_name or default_v
    backing_name = backing_name or default_b
    vocal = signals.signal(vocal_name)

    if recipe == "masking_static":
        stems = signals.masking_stems()
        return R.apply_recipe(issue, recipe, severity, vocal,
                              signals.sum_stems(stems), SR, stems=stems)
    if recipe == "too_dry_dereverb":
        return R.apply_recipe(issue, recipe, severity, vocal,
                              signals.signal(backing_name), SR,
                              dry_vocal=signals.vocal_full())
    return R.apply_recipe(issue, recipe, severity, vocal,
                          signals.signal(backing_name), SR, seed=seed)


def describe(result: R.RecipeResult, source_vocal: np.ndarray) -> None:
    verdict = "ACCEPTED" if result.eligible else "REJECTED"
    print(f"  {result.severity:<7} {verdict}"
          + (f" -- {result.reason}" if result.reason else ""))
    if not result.eligible:
        return
    before, after = source_vocal, result.vocal
    print(f"          level {m.rms_db(before):+7.2f} -> {m.rms_db(after):+7.2f} dBFS"
          f" | loudness {m.loudness_lufs(before, SR):+7.2f} -> "
          f"{m.loudness_lufs(after, SR):+7.2f} LUFS"
          f" | crest {m.crest_factor_db(before):5.2f} -> "
          f"{m.crest_factor_db(after):5.2f} dB")
    problems = V.state_problems(result, SR, expected_samples=len(source_vocal))
    if problems:
        print(f"          well-formedness: {'; '.join(str(p) for p in problems)}")


def show_one(issue: str, recipe: str, seed: int) -> None:
    print(f"\n{recipe}  (issue: {issue})")
    print(f"  {R.REGISTRY[issue][recipe].__doc__.strip().splitlines()[0]}")
    trims = "normalizes loudness" if R.trims_loudness(recipe) else (
        f"does NOT normalize loudness -- {R.NO_LOUDNESS_TRIM[recipe]}")
    print(f"  {trims}")

    vocal_name, backing_name = ACCEPTING_INPUTS.get(
        recipe, ("vocal_full", "backing_full"))
    print(f"\n  on {vocal_name} + {backing_name}:")
    for severity in iss.severities():
        print(f"    parameters: {R.PARAMETERS[recipe][severity]}")
        describe(render(recipe, severity, seed=seed),
                 signals.signal(vocal_name))

    if recipe in REJECTING_INPUTS:
        rv, rb, rsev = REJECTING_INPUTS[recipe]
        print(f"\n  and on {rv} + {rb}, which trips its gate:")
        describe(render(recipe, rsev, rv, rb, seed=seed), signals.signal(rv))


def show_all(seed: int) -> None:
    print("Every recipe, on the fixture that reaches its accepting branch.\n")
    print(f"{'issue':<17} {'recipe':<26} mild    medium  severe")
    print("-" * 70)
    for issue in iss.issues():
        for recipe in R.recipes_for(issue):
            marks = []
            for severity in iss.severities():
                marks.append("accept " if render(recipe, severity, seed=seed)
                             .eligible else "reject ")
            print(f"{issue:<17} {recipe:<26} {''.join(marks)}")
    print("\n`too_loud_level` and `too_loud_level_clipped` share one ladder "
          "with inverted\ngates, so they accept at opposite severities. That "
          "is by design.")


def show_ladders() -> None:
    print("Severity ladders, read from live code.\n")
    print(f"{'recipe':<26} {'parameter':<20} {'mild / medium / severe':<26} "
          f"trims")
    print("-" * 82)
    for row in V.ladder_report():
        ladder = " / ".join(f"{v:g}" for v in row["ladder"])
        print(f"{row['recipe']:<26} {row['parameter']:<20} {ladder:<26} "
              f"{'yes' if row['trims_loudness'] else 'no'}")


def write_audio(out_dir: Path, recipe: str, seed: int) -> None:
    import soundfile as sf
    out_dir.mkdir(parents=True, exist_ok=True)
    vocal_name, _ = ACCEPTING_INPUTS.get(recipe, ("vocal_full", "backing_full"))
    sf.write(out_dir / f"{recipe}__clean.wav", signals.signal(vocal_name), SR)
    for severity in iss.severities():
        result = render(recipe, severity, seed=seed)
        if not result.eligible:
            continue
        sf.write(out_dir / f"{recipe}__{severity}.wav", result.vocal, SR)
        n = min(len(result.vocal), len(result.backing))
        sf.write(out_dir / f"{recipe}__{severity}__blend.wav",
                 result.vocal[:n] + result.backing[:n], SR)
    print(f"wrote WAVs to {out_dir}/")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--issue", default="muddy")
    ap.add_argument("--recipe", default=None,
                    help="default: the issue's first recipe")
    ap.add_argument("--seed", type=int, default=0,
                    help="controls the four recipes that sample a parameter")
    ap.add_argument("--all", action="store_true",
                    help="accept/reject for every recipe and severity")
    ap.add_argument("--ladders", action="store_true",
                    help="every severity ladder")
    ap.add_argument("--write", type=Path, metavar="DIR",
                    help="also render the chosen recipe to WAV files")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        accepted = set()
        for issue in iss.issues():
            for recipe in R.recipes_for(issue):
                for severity in iss.severities():
                    result = render(recipe, severity)
                    assert np.all(np.isfinite(result.vocal)), recipe
                    if result.eligible:
                        accepted.add(recipe)
        missing = set(R.all_recipes()) - accepted
        assert not missing, f"no accepting case for {sorted(missing)}"
        print(f"apply_recipe: ok ({len(R.all_recipes())} recipes, "
              f"all reached an accepting branch)")
        return 0

    if args.ladders:
        show_ladders()
        return 0
    if args.all:
        show_all(args.seed)
        return 0

    try:
        iss.require_issue(args.issue)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 2
    recipe = args.recipe or R.recipes_for(args.issue)[0]
    if recipe not in R.REGISTRY[args.issue]:
        print(f"{recipe!r} does not realize {args.issue!r}; its recipes are "
              f"{', '.join(R.recipes_for(args.issue))}", file=sys.stderr)
        return 2

    show_one(args.issue, recipe, args.seed)
    if args.write:
        write_audio(args.write, recipe, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

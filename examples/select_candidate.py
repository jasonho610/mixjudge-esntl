#!/usr/bin/env python3
"""Rank a 31-candidate processing menu by issue evidence, then grade the pick.

    export MIXJUDGE_CLAP_CKPT=.../music_audioset_epoch_15_esc_90.14.pt
    export MIXJUDGE_MODEL_CKPT=.../b2_joint_stage3_text2_best.pt

    python examples/select_candidate.py
    python examples/select_candidate.py --policy max --show-menu
    python examples/select_candidate.py --vocal raw.wav --backing band.wav \
        --professional pro.wav
    python examples/select_candidate.py --smoke

The professional version is revealed only AFTER the pick. That ordering is the
experiment, so this script keeps it: the model scores candidates, a candidate
is chosen, and only then is the reference loaded and the distance computed.

On the synthetic fixtures the model picks badly — they are harmonic stacks and
band noise, nothing like the real vocals the paper evaluates on. Pass your own
audio to see it do something meaningful.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
sys.path.insert(0, str(FIXTURES))

import signals  # noqa: E402

from mixjudge.curriculum import issues as iss  # noqa: E402
from mixjudge.inference import evidence as E  # noqa: E402
from mixjudge.inference import menu_selection as M  # noqa: E402

SR = signals.SR


def explain_the_menu() -> None:
    settings = M.candidate_settings()
    singles = sorted(n for n in settings if "=" in n and "," not in n)
    combos = sorted(n for n in settings if "," in n)
    print(f"The fixed menu: {len(settings)} candidates, identical for every "
          f"clip and every system.\n")
    print(f"  1  no edit")
    print(f"  {len(singles)} single-control settings, over five controls:")
    for control, values in M.CHAIN:
        nonzero = [v for v in values if v != 0.0]
        print(f"       {control:<10} {nonzero}")
    print(f"  {len(combos)} two-control combinations, from "
          f"{len(M.COMBOS)} control pairs:")
    for first, second in M.COMBOS:
        print(f"       {first} + {second}")
    print("\n  Signed grids are deliberate: a candidate can push a control "
          "the wrong\n  way, which makes this a genuine choice rather than a "
          "severity dial.")


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if rate != SR:
        raise SystemExit(f"{path.name} is {rate} Hz; expected {SR} Hz")
    return np.ascontiguousarray(audio, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="mean", choices=list(E.POLICIES),
                    help="mean or max evidence (default: mean)")
    ap.add_argument("--vocal", type=Path, help="a raw 44.1 kHz mono vocal")
    ap.add_argument("--backing", type=Path, help="its 44.1 kHz mono backing")
    ap.add_argument("--professional", type=Path,
                    help="the held-out professional vocal, for grading only")
    ap.add_argument("--show-menu", action="store_true",
                    help="list every candidate with its score and distance")
    ap.add_argument("--clap-checkpoint", type=Path)
    ap.add_argument("--model-checkpoint", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        # Everything except the model: render the menu, select on synthetic
        # scores, grade, and summarize.
        vocal = signals.vocal_full()
        menu = M.build_menu(vocal, SR)
        assert len(menu) == 31, len(menu)
        rng = np.random.default_rng(0)
        evidence = {name: {issue: float(v) for issue, v in
                           zip(iss.issues(),
                               rng.standard_normal(len(iss.issues())))}
                    for name in menu}
        aggregates = M.aggregate_menu(evidence, policy="mean")
        selection = M.grade(M.select(aggregates, policy="mean"), menu,
                            signals.vocal_reverberant(), SR)
        assert selection.pick in menu
        assert np.isfinite(selection.distance_of_pick)
        summary = M.summarize([selection])
        assert summary["n_clips"] == 1
        print(f"select_candidate: ok (31 candidates rendered, selected, "
              f"graded; weights not required)")
        return 0

    clap = args.clap_checkpoint or os.environ.get("MIXJUDGE_CLAP_CKPT")
    model_path = args.model_checkpoint or os.environ.get("MIXJUDGE_MODEL_CKPT")
    if not clap or not model_path or not Path(clap).is_file() \
            or not Path(model_path).is_file():
        explain_the_menu()
        print("\nTo score it, set MIXJUDGE_CLAP_CKPT and MIXJUDGE_MODEL_CKPT "
              "— see\n`python -m mixjudge.model.checkpoint --list`.")
        return 0

    if args.vocal is not None:
        if args.backing is None:
            raise SystemExit("--vocal needs --backing")
        vocal, backing = load_audio(args.vocal), load_audio(args.backing)
        professional = (load_audio(args.professional)
                        if args.professional else None)
        label = args.vocal.name
    else:
        vocal, backing = signals.vocal_full(), signals.backing_full()
        professional = signals.vocal_reverberant()
        label = "synthetic fixture (vocal_full)"

    from mixjudge.model.mixjudge import MixJudge
    print(f"loading {Path(model_path).name} ...")
    model = MixJudge.from_checkpoint(model_path, clap, device="cpu")

    print(f"rendering the menu for {label} ...")
    menu = M.build_menu(vocal, SR)
    print(f"  {len(menu)} candidates, bell centred at "
          f"{M.bell_frequency(vocal, SR):.0f} Hz")

    print(f"scoring with {args.policy} evidence (the professional version is "
          f"NOT loaded yet) ...")
    clean_anchor = model.embed_text([iss.clean_anchor()])[0]
    evidence = {}
    for name, audio in menu.items():
        similarities = model.score_issues(audio, backing)
        state = model.embed_state(audio, backing)
        evidence[name] = E.issue_evidence(similarities,
                                           float(clean_anchor @ state))

    aggregates = M.aggregate_menu(evidence, policy=args.policy)
    selection = M.select(aggregates, policy=args.policy)

    print(f"\n  selected: {selection.pick}")
    print(f"  {args.policy} evidence = {aggregates[selection.pick]:+.4f} "
          f"(lower is less problematic)")
    strongest = max(evidence[selection.pick], key=evidence[selection.pick].get)
    print(f"  its strongest remaining issue: {strongest} "
          f"({evidence[selection.pick][strongest]:+.4f})")

    if professional is None:
        print("\nNo --professional given, so nothing is graded. That is the "
              "normal\nway to use this: the reference is only needed to "
              "measure how a pick did.")
        return 0

    print("\nnow revealing the professional version for grading only ...")
    M.grade(selection, menu, professional, SR)
    print(f"  D(no edit)   = {selection.distance_of_no_edit:.3f}")
    print(f"  D(pick)      = {selection.distance_of_pick:.3f}")
    print(f"  D(oracle)    = {selection.distances[selection.oracle]:.3f}  "
          f"({selection.oracle})")
    print(f"  closer than no edit: {selection.closer}")
    print(f"  recovery     = {selection.recovery:+.3f}  "
          f"(0 = no improvement, 1 = the menu's oracle)")
    print(f"  oracle rank  = {selection.oracle_rank} of {len(menu)}  "
          f"(chance {(len(menu) + 1) / 2:.0f})")
    print(f"  rho_menu     = {selection.rank_correlation:+.3f}")

    if args.show_menu:
        print(f"\n  {'candidate':<28} {'evidence':>10} {'D':>8}")
        print("  " + "-" * 48)
        for name in sorted(aggregates, key=lambda n: aggregates[n]):
            mark = " <-- picked" if name == selection.pick else (
                " <-- oracle" if name == selection.oracle else "")
            print(f"  {name:<28} {aggregates[name]:>+10.4f} "
                  f"{selection.distances[name]:>8.3f}{mark}")

    print("\nRead these against chance, not zero: the closer rate floors near "
          ".380 and\nmedian recovery floors at -.291, because most of the menu "
          "makes things worse.")
    if args.vocal is None:
        print("\nAnd this is a synthetic fixture. The paper's R_med of .665 "
              "is measured on\nreal vocals; nothing here is evidence about "
              "the model's judgment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

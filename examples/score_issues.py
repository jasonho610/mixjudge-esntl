#!/usr/bin/env python3
"""Score a mix state against the 11 issue anchors, and show its issue evidence.

    export MIXJUDGE_CLAP_CKPT=.../music_audioset_epoch_15_esc_90.14.pt
    export MIXJUDGE_MODEL_CKPT=.../b2_joint_stage3_text2_best.pt

    python examples/score_issues.py
    python examples/score_issues.py --recipe muddy_tone --severity severe
    python examples/score_issues.py --vocal my_vocal.wav --backing my_band.wav
    python examples/score_issues.py --smoke

Without the checkpoints this explains what it would do and exits cleanly, so
the command is safe to run in a fresh checkout.

A caution about the synthetic fixtures: they are harmonic stacks and band
noise, far out of distribution from the real vocals the paper evaluates on.
They verify the code path, not the model's judgment. For what the model's
judgment is actually worth, see the paper's Table 1.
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
from mixjudge.curriculum import recipes as R  # noqa: E402
from mixjudge.inference import evidence as E  # noqa: E402

SR = signals.SR


def resolve_checkpoints(args) -> tuple[Path, Path] | None:
    clap = args.clap_checkpoint or os.environ.get("MIXJUDGE_CLAP_CKPT")
    model = args.model_checkpoint or os.environ.get("MIXJUDGE_MODEL_CKPT")
    if not clap or not model:
        return None
    clap, model = Path(clap), Path(model)
    if not clap.is_file() or not model.is_file():
        return None
    return clap, model


def explain_without_checkpoints() -> int:
    from mixjudge.model.checkpoint import HF_REPO, RELEASED_CHECKPOINTS
    print("This example needs the released weights, which are not here yet.\n")
    print(f"Download from https://huggingface.co/{HF_REPO} :\n")
    for name, meta in RELEASED_CHECKPOINTS.items():
        if meta["arm"] in (None, "b2_joint_stage3_text2"):
            print(f"  {name}")
            print(f"    {meta['role']}  ({meta['bytes'] / 1e6:.0f} MB)")
    print("\nThen:\n")
    print("  export MIXJUDGE_CLAP_CKPT=.../fae3e9c087f2909c__music_audioset"
          "_epoch_15_esc_90.14.pt")
    print("  export MIXJUDGE_MODEL_CKPT=.../e644dd4d6ce71d56__b2_joint"
          "_stage3_text2_best.pt")
    print("  python -m mixjudge.model.checkpoint --verify $MIXJUDGE_MODEL_CKPT")
    print("  python examples/score_issues.py\n")
    print("Meanwhile, what this example would show — the 11 issue anchors the "
          "model is\nqueried with:\n")
    for issue, anchor in iss.anchor_panel():
        print(f"  {issue:<18} {anchor}")
    print(f"\n  {'clean (q_0)':<18} {iss.clean_anchor()}")
    print("\nand the evidence definition it would report:\n")
    print("  e_i(A) = s(A, q_i) - s(A, q_0)")
    return 0


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if rate != SR:
        raise SystemExit(
            f"{path.name} is {rate} Hz; the curriculum is {SR} Hz. Resample "
            f"it first — the model's scores are not rate-invariant.")
    return np.ascontiguousarray(audio, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocal", type=Path, help="a 44.1 kHz mono vocal")
    ap.add_argument("--backing", type=Path, help="a 44.1 kHz mono backing")
    ap.add_argument("--recipe", help="degrade the fixture vocal first")
    ap.add_argument("--severity", default="severe",
                    choices=list(iss.severities()))
    ap.add_argument("--clap-checkpoint", type=Path)
    ap.add_argument("--model-checkpoint", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        # Exercises everything that does not need weights: the anchor panel,
        # the evidence arithmetic, and the policies.
        panel = iss.anchor_panel()
        assert len(panel) == 11
        fake = {issue: 0.1 * i for i, (issue, _) in enumerate(panel)}
        ev = E.issue_evidence(fake, clean_similarity=0.2)
        assert set(ev) == set(fake)
        policies = E.evidence_policies(ev)
        assert set(policies) == {"mean", "max"}
        print("score_issues: ok (evidence arithmetic; weights not required)")
        return 0

    checkpoints = resolve_checkpoints(args)
    if checkpoints is None:
        return explain_without_checkpoints()

    if (args.vocal is None) != (args.backing is None):
        raise SystemExit("--vocal and --backing go together")

    if args.vocal is not None:
        vocal, backing = load_audio(args.vocal), load_audio(args.backing)
        label = f"{args.vocal.name} + {args.backing.name}"
    else:
        vocal, backing = signals.vocal_full(), signals.backing_full()
        label = "synthetic fixture (vocal_full + backing_full)"
        if args.recipe:
            issue = R.issue_of(args.recipe)
            result = R.apply_recipe(issue, args.recipe, args.severity, vocal,
                                    backing, SR, seed=0, measure_result=False)
            if not result.eligible:
                raise SystemExit(
                    f"{args.recipe}/{args.severity} was rejected on the "
                    f"fixture: {result.reason}")
            vocal, backing = result.vocal, result.backing
            label += f", degraded with {args.recipe}/{args.severity}"

    from mixjudge.model.mixjudge import MixJudge
    clap, model_path = checkpoints
    print(f"loading {model_path.name} ...")
    model = MixJudge.from_checkpoint(model_path, clap, device="cpu")
    print(f"  {model.checkpoint_info.scope} arm, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    print(f"\nstate: {label}\n")
    similarities = model.score_issues(vocal, backing)
    clean_similarity = float(
        model.embed_text([iss.clean_anchor()])[0] @ model.embed_state(vocal,
                                                                      backing))
    ev = E.issue_evidence(similarities, clean_similarity)

    print(f"  clean similarity s(A, q_0) = {clean_similarity:+.4f}\n")
    print(f"  {'issue':<18} {'s(A, q_i)':>10} {'evidence':>10}")
    print("  " + "-" * 40)
    for issue, value in sorted(ev.items(), key=lambda kv: -kv[1]):
        print(f"  {issue:<18} {similarities[issue]:>+10.4f} {value:>+10.4f}")

    policies = E.evidence_policies(ev)
    print(f"\n  mean evidence    {policies['mean']:+.4f}")
    print(f"  maximum evidence {policies['max']:+.4f}  "
          f"({max(ev, key=ev.get)})")

    print("\nEvidence is clean-relative, for comparing versions of the SAME "
          "clip.\nIt is not a probability and not a cross-song quality meter.")
    if args.vocal is None:
        print("\nAnd these are synthetic fixtures — far out of distribution "
              "from real\nvocals. They exercise the code path, not the model's "
              "judgment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

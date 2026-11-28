#!/usr/bin/env python3
"""Show the caption grammar: what text the curriculum pairs with a state.

    python examples/generate_caption.py
    python examples/generate_caption.py --issue muddy --severity severe
    python examples/generate_caption.py --negatives --issue harsh
    python examples/generate_caption.py --smoke

Captions are template-generated and deterministic. Re-running with the same
`--seed` gives the same text, which is why a corpus can be recaptioned without
re-rendering its audio.
"""

from __future__ import annotations

import argparse
import sys

from mixjudge.curriculum import captions as cap
from mixjudge.curriculum import issues as iss


def show_vocabulary() -> None:
    print("The curriculum covers 11 issues plus clean.\n")
    print(f"{'issue':<18} {'opposite':<18} axis")
    print("-" * 52)
    for issue in iss.issues():
        rival = iss.opposite_of(issue) or "—"
        axis = iss.axis_of(issue) or "(one-sided)"
        print(f"{issue:<18} {rival:<18} {axis}")
    print("\n`masking` has no named opposite. That is deliberate: it is a "
          "one-sided\nrelational problem, so no twelfth symmetric label is "
          "forced, and it is\nexcluded from the opposite-issue loss and "
          "scoring.")


def show_captions(issue: str, seed: int) -> None:
    print(f"\nCaptions for {issue!r} — "
          f"'The [subject] [is/sounds] [degree] [quality] [scope]'\n")
    for severity in iss.severities():
        print(f"  {severity}:")
        for caption in cap.captions_for_state(issue, "vocal",
                                              severity=severity, seed=seed):
            mark = "degree" if caption.qualified else "      "
            print(f"    [{mark}] {caption.text}")
    print("\n  degree-neutral (no severity assigned):")
    for caption in cap.captions_for_state(issue, "vocal", seed=seed):
        print(f"    [      ] {caption.text}")

    print(f"\n  the fixed issue anchor, which carries no severity at all:")
    print(f"    {iss.anchors()[issue]}")
    print(f"\n  the evaluation query sentence, from a separate pool:")
    print(f"    {iss.eval_template(issue, 'medium')}")


def show_negatives(issue: str, seed: int) -> None:
    print(f"\nHard negatives for {issue!r}, by swapping exactly one slot:\n")
    negatives = cap.slot_swap_negatives(issue, "vocal", seed=seed)
    for kind in ("direction_swap", "issue_swap", "subject_swap"):
        if kind not in negatives:
            print(f"  {kind}: not applicable — {issue} has no named opposite")
            continue
        print(f"  {kind}:")
        for caption in negatives[kind]:
            print(f"    {caption.text}")


def show_record_caption() -> None:
    record = {"song_id": "example_song", "recipe": "muddy_tone",
              "dimension": "muddy", "severity": "severe", "segment_start": 0}
    print("\nFor a corpus record, the caption is chosen deterministically "
          "from the\nrecord's own identity — no RNG state, no iteration "
          "order:\n")
    print(f"  record:  {record}")
    print(f"  caption: {cap.caption_for_record(record)!r}")
    print(f"\n  same record again: "
          f"{cap.caption_for_record(dict(record))!r}")
    clean = {"song_id": "example_song", "recipe": "clean",
             "dimension": "clean", "severity": "clean", "segment_start": 0}
    print(f"  the clean state:   {cap.caption_for_record(clean)!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--issue", default="muddy",
                    help="which issue to caption (default: muddy)")
    ap.add_argument("--severity", choices=list(iss.severities()),
                    help="show only this severity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--negatives", action="store_true",
                    help="also show the slot-swap hard negatives")
    ap.add_argument("--smoke", action="store_true",
                    help="run silently as a self-check and exit")
    args = ap.parse_args()

    if args.smoke:
        for issue in iss.issues():
            for severity in (None, *iss.severities()):
                variants = cap.captions_for_state(issue, "vocal",
                                                  severity=severity, seed=0)
                assert variants, f"no caption for {issue}/{severity}"
            assert iss.anchors()[issue]
        assert cap.caption_for_record(
            {"song_id": "s", "recipe": "r", "dimension": "muddy",
             "severity": "mild", "segment_start": 0})
        print("generate_caption: ok")
        return 0

    try:
        iss.require_issue(args.issue)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 2

    show_vocabulary()
    if args.severity:
        print(f"\nCaptions for {args.issue!r} at {args.severity}:\n")
        for caption in cap.captions_for_state(args.issue, "vocal",
                                              severity=args.severity,
                                              seed=args.seed):
            print(f"  {caption.text}")
    else:
        show_captions(args.issue, args.seed)
    if args.negatives:
        show_negatives(args.issue, args.seed)
    show_record_caption()
    return 0


if __name__ == "__main__":
    sys.exit(main())

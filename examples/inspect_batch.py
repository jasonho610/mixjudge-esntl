#!/usr/bin/env python3
"""Build a same-content training batch and show what it supervises.

    python examples/inspect_batch.py
    python examples/inspect_batch.py --seed 7 --groups 12
    python examples/inspect_batch.py --matrix
    python examples/inspect_batch.py --smoke

Runs on a synthetic corpus of record dictionaries — no audio, no checkpoint.
What matters here is the *structure*: which states land in a group together,
which pairs the state-matching loss treats as positive, and which ordered pairs
the ranking loss sees.
"""

from __future__ import annotations

import argparse
import random
import sys

from mixjudge.curriculum import grouping as G
from mixjudge.curriculum import issues as iss
from mixjudge.curriculum import recipes as R
from mixjudge.curriculum import targets as T


def synthetic_corpus(n_songs: int = 4, n_segments: int = 2) -> list[dict]:
    """A record list shaped like a generated corpus.

    Every issue's first recipe at all three severities, plus a clean state, for
    each clip. A real corpus is sparser — a recipe that found a clip ineligible
    contributes nothing — which is why `build_groups` tolerates missing cells.
    """
    records = []
    for song in range(n_songs):
        for segment in range(n_segments):
            records.append({
                "song_id": f"song_{chr(ord('a') + song)}",
                "segment_start": segment * 441000,
                "recipe": "clean", "severity": "clean", "dimension": "clean"})
            for issue in iss.issues():
                recipe = sorted(R.REGISTRY[issue])[0]
                for severity in iss.severities():
                    records.append({
                        "song_id": f"song_{chr(ord('a') + song)}",
                        "segment_start": segment * 441000,
                        "recipe": recipe, "severity": severity,
                        "dimension": issue})
    return records


def show_batch(records, groups, limit: int) -> None:
    summary = G.group_summary(groups)
    print(f"{summary['n_groups']} groups over {summary['n_clips']} clips, "
          f"{summary['n_states']} states total")
    print(f"  {summary['by_kind'].get(G.SEVERITY_GROUP, 0)} severity + "
          f"{summary['by_kind'].get(G.COMPARISON_GROUP, 0)} comparison")
    print(f"  sizes: {summary['sizes']}\n")

    for group in groups[:limit]:
        print(f"  {G.describe_group(group, records)}")
    if len(groups) > limit:
        print(f"  ... and {len(groups) - limit} more")


def show_severity_group(records, groups) -> None:
    group = next((g for g in groups if g.kind == G.SEVERITY_GROUP), None)
    if group is None:
        print("\n(no severity group in this batch)")
        return
    print(f"\nA severity group — {G.describe_group(group, records)}")
    print("  It supervises ORDER. The ranking loss uses every ordered pair, "
          "clean included:")
    ranks = T.severity_ranks(group, records)
    for i, j in T.ranking_pairs(group, records):
        hi, lo = records[group.members[i]], records[group.members[j]]
        name = lambda r: ("clean" if r["recipe"] == "clean"
                          else f"{r['recipe']}/{r['severity']}")
        print(f"    s({name(hi)}) > s({name(lo)})"
              f"      [rank {ranks[i]} > {ranks[j]}]")


def show_comparison_group(records, groups) -> None:
    group = next((g for g in groups if g.kind == G.COMPARISON_GROUP), None)
    if group is None:
        print("\n(no comparison group in this batch)")
        return
    print(f"\nA comparison group — {G.describe_group(group, records)}")
    print("  It supervises DISCRIMINATION: one severity, different issues, so "
          "the only\n  thing that varies is which issue is present.")
    severities = {records[i]["severity"] for i in group.members[1:]}
    print(f"    shared nominal severity: {severities.pop()}")
    print(f"    issues: "
          f"{', '.join(records[i]['dimension'] for i in group.members[1:])}")


def show_targets(records, groups) -> None:
    group = next((g for g in groups if g.kind == G.COMPARISON_GROUP),
                 groups[0])
    batch = [records[i] for i in group.members]
    print(f"\nState-matching targets within one group "
          f"({G.describe_group(group, records)}):\n")
    print(T.format_target_matrix(T.siglip_targets(batch), batch))

    print("\nAnd the part that matters most — the SAME state drawn from two "
          "different\nclips is a positive pair:\n")
    cross = [
        {"song_id": "song_a", "recipe": "muddy_tone", "severity": "medium",
         "dimension": "muddy"},
        {"song_id": "song_b", "recipe": "muddy_tone", "severity": "medium",
         "dimension": "muddy"},
        {"song_id": "song_b", "recipe": "muddy_tone", "severity": "severe",
         "dimension": "muddy"},
        {"song_id": "song_a", "recipe": "dull_air", "severity": "medium",
         "dimension": "dull"},
    ]
    for i, record in enumerate(cross):
        print(f"    {i}: {record['song_id']} {record['recipe']}/"
              f"{record['severity']}")
    print()
    print(T.format_target_matrix(T.siglip_targets(cross), cross))
    print("\n  Row 0 and row 1 are positive despite being different songs: "
          "that is what\n  pushes the model toward the issue and away from the "
          "song.")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42,
                    help="the submitted runs use 42")
    ap.add_argument("--groups", type=int, default=12,
                    help="how many groups to print (the submitted batch is 12)")
    ap.add_argument("--songs", type=int, default=4)
    ap.add_argument("--no-balance", action="store_true",
                    help="disable the inverse-frequency recipe bias that the "
                         "submitted configuration enables")
    ap.add_argument("--matrix", action="store_true",
                    help="also print the state-matching target matrices")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    records = synthetic_corpus(n_songs=args.songs)
    groups = G.build_groups(records, random.Random(args.seed),
                            balance_recipes=not args.no_balance)

    if args.smoke:
        assert groups, "no groups built"
        for group in groups:
            clips = {G.clip_key(records[i]) for i in group.members}
            assert len(clips) == 1, f"group spans clips: {clips}"
        targets = T.siglip_targets([records[i] for i in groups[0].members])
        assert targets.shape == (len(groups[0]), len(groups[0]))
        print(f"inspect_batch: ok ({len(groups)} groups, "
              f"one clip each)")
        return 0

    print(f"Corpus: {len(records)} records over "
          f"{len({G.clip_key(r) for r in records})} clips "
          f"({args.songs} songs x 2 segments)\n")
    show_batch(records, groups, args.groups)
    show_severity_group(records, groups)
    show_comparison_group(records, groups)
    if args.matrix:
        show_targets(records, groups)
    else:
        print("\n(pass --matrix to see the state-matching target matrices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

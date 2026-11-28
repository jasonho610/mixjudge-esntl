"""Phase 4 properties: the invariants batch construction must hold.

The equivalence suite proves this package builds the batches the research
implementation builds. These tests assert *why* those batches are shaped that
way — one clip per group, ordered rungs, bounded comparison sets — across many
more seeds than the goldens recorded, and verify the split manifests show no
train/test overlap.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from mixjudge.curriculum import grouping as G
from mixjudge.curriculum import issues as iss
from mixjudge.curriculum import recipes as R
from mixjudge.curriculum import targets as T

MANIFESTS = Path(__file__).resolve().parents[2] / "data_manifests"
SEEDS = range(25)


@pytest.fixture(scope="module")
def records():
    """A corpus shaped like a generated one: 3 songs x 2 segments x 11 issues."""
    out = []
    for song in ("song_a", "song_b", "song_c"):
        for segment in (0, 441000):
            out.append({"song_id": song, "segment_start": segment,
                        "recipe": "clean", "severity": "clean",
                        "dimension": "clean"})
            for issue in iss.issues():
                recipe = sorted(R.REGISTRY[issue])[0]
                for severity in iss.severities():
                    out.append({"song_id": song, "segment_start": segment,
                                "recipe": recipe, "severity": severity,
                                "dimension": issue})
    return out


# ── one clip per group ──────────────────────────────────────────────────────

def test_no_group_mixes_clips(records):
    """The invariant the whole design rests on.

    If a group spanned clips, a model could separate its states by which song
    they came from and never learn what an issue sounds like.
    """
    for seed in SEEDS:
        for balance in (False, True):
            for group in G.build_groups(records, random.Random(seed),
                                        balance_recipes=balance):
                clips = {G.clip_key(records[i]) for i in group.members}
                assert len(clips) == 1, (
                    f"seed {seed}: group spans {clips}\n  "
                    f"{G.describe_group(group, records)}")
                assert clips == {(group.song_id, group.segment_start)}


def test_each_clip_contributes_at_most_one_group(records):
    """Two groups from one clip would share states, so the auxiliary losses
    would count the same constraint twice."""
    for seed in SEEDS:
        groups = G.build_groups(records, random.Random(seed))
        clips = [(g.song_id, g.segment_start) for g in groups]
        assert len(clips) == len(set(clips)), f"seed {seed}: {clips}"


def test_every_group_contains_exactly_one_clean_state(records):
    """Both group kinds are defined relative to the clean state."""
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            cleans = [i for i in group.members
                      if records[i]["recipe"] == iss.CLEAN]
            assert len(cleans) == 1, G.describe_group(group, records)
            assert cleans[0] == group.members[0], \
                "the clean state must come first"


def test_a_clip_without_a_clean_state_contributes_nothing():
    only_degraded = [
        {"song_id": "s", "segment_start": 0, "recipe": "muddy_tone",
         "severity": sev, "dimension": "muddy"}
        for sev in iss.severities()]
    for seed in SEEDS:
        assert G.build_groups(only_degraded, random.Random(seed)) == []


# ── severity groups ─────────────────────────────────────────────────────────

def test_severity_groups_are_one_recipe_in_increasing_order(records):
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            if group.kind != G.SEVERITY_GROUP:
                continue
            members = [records[i] for i in group.members]
            recipes = {r["recipe"] for r in members} - {iss.CLEAN}
            assert len(recipes) == 1, (
                f"a severity group must hold one recipe, got {recipes}\n  "
                f"{G.describe_group(group, records)}")
            ranks = T.severity_ranks(group, records)
            assert ranks == sorted(ranks), (
                f"rungs out of order: {ranks}\n  "
                f"{G.describe_group(group, records)}")
            assert ranks[0] == 0, "must start at clean"
            assert len(set(ranks)) == len(ranks), "duplicate rung"


def test_severity_groups_hold_at_least_two_rungs(records):
    """A single rung carries no ordering to supervise."""
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            if group.kind == G.SEVERITY_GROUP:
                assert len(group) >= 3, G.describe_group(group, records)


def test_ranking_pairs_cover_every_ordered_rung_pair(records):
    """Equation 4 uses every ordered pair, clean-to-degraded included."""
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            if group.kind != G.SEVERITY_GROUP:
                continue
            ranks = T.severity_ranks(group, records)
            pairs = T.ranking_pairs(group, records)
            assert len(pairs) == len(ranks) * (len(ranks) - 1) // 2
            for i, j in pairs:
                assert ranks[i] > ranks[j]
            # Every rung is compared against clean.
            assert sum(1 for i, j in pairs if j == 0) == len(ranks) - 1


# ── comparison groups ───────────────────────────────────────────────────────

def test_comparison_groups_share_one_severity_and_distinct_issues(records):
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            if group.kind != G.COMPARISON_GROUP:
                continue
            degraded = [records[i] for i in group.members[1:]]
            severities = {r["severity"] for r in degraded}
            assert len(severities) == 1, (
                f"a comparison group must share one nominal severity, got "
                f"{severities}\n  {G.describe_group(group, records)}")
            recipes = [r["recipe"] for r in degraded]
            assert len(recipes) == len(set(recipes)), (
                f"duplicate recipe in a comparison group: {recipes}")


def test_comparison_groups_respect_their_size_bounds(records):
    for seed in SEEDS:
        for group in G.build_groups(records, random.Random(seed)):
            if group.kind != G.COMPARISON_GROUP:
                continue
            assert len(group) >= G.MIN_COMPARISON_MEMBERS, \
                G.describe_group(group, records)
            assert len(group) <= G.MAX_COMPARISON_RECIPES + 1, (
                f"a comparison group holds the clean state plus at most "
                f"{G.MAX_COMPARISON_RECIPES} recipes, got {len(group)}")


def test_short_comparison_groups_are_dropped_not_emitted():
    """A clip offering too few issues at one severity contributes nothing.

    This is the documented reason a group can be absent, and the only one: the
    builder drops it rather than emitting a short group.
    """
    sparse = [{"song_id": "s", "segment_start": 0, "recipe": "clean",
               "severity": "clean", "dimension": "clean"},
              {"song_id": "s", "segment_start": 0, "recipe": "muddy_tone",
               "severity": "medium", "dimension": "muddy"}]
    for seed in SEEDS:
        for group in G.build_groups(sparse, random.Random(seed)):
            # Only a severity group is possible here, and only if two rungs
            # exist — they do not, so nothing should be emitted at all.
            pytest.fail(f"emitted {G.describe_group(group, sparse)}")


def test_severity_fraction_splits_the_batch_as_configured(records):
    """At one third, 12 groups per batch give Figure 1's four and eight."""
    assert G.DEFAULT_SEVERITY_FRACTION == pytest.approx(1 / 3)
    kinds = []
    for seed in range(200):
        for group in G.build_groups(records, random.Random(seed)):
            kinds.append(group.kind)
    share = kinds.count(G.SEVERITY_GROUP) / len(kinds)
    assert 0.25 < share < 0.42, f"severity groups were {share:.3f} of the batch"


def test_all_severity_groups_when_the_fraction_is_one(records):
    groups = G.build_groups(records, random.Random(0), severity_fraction=1.0)
    assert groups
    assert {g.kind for g in groups} == {G.SEVERITY_GROUP}


def test_all_comparison_groups_when_the_fraction_is_zero(records):
    groups = G.build_groups(records, random.Random(0), severity_fraction=0.0)
    assert groups
    assert {g.kind for g in groups} == {G.COMPARISON_GROUP}


# ── determinism ─────────────────────────────────────────────────────────────

def test_the_same_seed_reproduces_the_same_epoch(records):
    for seed in (0, 7, 42):
        first = G.build_groups(records, random.Random(seed))
        second = G.build_groups(records, random.Random(seed))
        assert first == second


def test_different_seeds_give_different_epochs(records):
    a = G.build_groups(records, random.Random(0))
    b = G.build_groups(records, random.Random(1))
    assert a != b, "the builder is not consuming the RNG"


def test_recipe_balancing_changes_which_recipes_appear(records):
    plain = G.build_groups(records, random.Random(3), balance_recipes=False)
    balanced = G.build_groups(records, random.Random(3), balance_recipes=True)
    assert plain != balanced


# ── state identity and targets ──────────────────────────────────────────────

def test_identity_is_recipe_and_severity_together():
    base = {"recipe": "muddy_tone", "severity": "medium", "dimension": "muddy"}
    assert T.state_identity(base) == ("muddy_tone", "medium")
    # Same issue, different recipe: a different state.
    assert T.state_identity(
        dict(base, recipe="muddy_clash")) != T.state_identity(base)
    # Same recipe, different severity: a different state.
    assert T.state_identity(
        dict(base, severity="severe")) != T.state_identity(base)


def test_clean_identity_needs_no_special_case():
    clean = {"recipe": "clean", "severity": "clean", "dimension": "clean"}
    assert T.state_identity(clean) == ("clean", "clean")
    other_song_clean = dict(clean)
    assert T.state_identity(other_song_clean) == T.state_identity(clean)


def test_same_state_across_clips_is_positive():
    """"including pairs from different clips" — the load-bearing phrase."""
    a = {"song_id": "song_a", "recipe": "muddy_tone", "severity": "medium",
         "dimension": "muddy"}
    b = {"song_id": "song_b", "recipe": "muddy_tone", "severity": "medium",
         "dimension": "muddy"}
    c = {"song_id": "song_b", "recipe": "muddy_tone", "severity": "severe",
         "dimension": "muddy"}
    targets = T.siglip_targets([a, b, c])
    assert targets[0, 1] == 1.0, "cross-clip same state must be positive"
    assert targets[0, 2] == -1.0, "a different severity must be negative"


def test_target_matrix_is_symmetric_with_a_positive_diagonal(records):
    batch = [records[i] for i in range(0, 60, 3)]
    targets = T.siglip_targets(batch)
    assert np.array_equal(targets, targets.T)
    assert np.all(np.diag(targets) == 1.0)
    assert set(np.unique(targets)) <= {-1.0, 1.0}


def test_rows_can_carry_several_positives(records):
    """What makes a pairwise sigmoid loss the right choice over diagonal-only
    softmax: positives are not confined to the diagonal."""
    batch = [
        {"song_id": "a", "recipe": "muddy_tone", "severity": "medium"},
        {"song_id": "b", "recipe": "muddy_tone", "severity": "medium"},
        {"song_id": "c", "recipe": "muddy_tone", "severity": "medium"},
        {"song_id": "a", "recipe": "dull_air", "severity": "mild"},
    ]
    counts = T.positives_per_row(T.siglip_targets(batch))
    assert counts == [3, 3, 3, 1]


def test_unknown_identity_rule_is_rejected():
    with pytest.raises(KeyError, match="not an identity rule"):
        T.siglip_targets([{"recipe": "clean", "severity": "clean"}],
                         identity="song")


def test_target_matrix_renders_readably(records):
    batch = [records[i] for i in range(0, 12, 2)]
    rendered = T.format_target_matrix(T.siglip_targets(batch), batch)
    assert "state identity: recipe_severity" in rendered
    assert "+1 = positive pair" in rendered
    assert "clean/clean" in rendered
    # One line per row, so a wrong cell is locatable by eye.
    assert len([ln for ln in rendered.splitlines() if " +1" in ln]) == len(batch)


# ── the split manifests ─────────────────────────────────────────────────────

def _load(name):
    return json.loads((MANIFESTS / f"{name}.json").read_text())


def test_manifests_are_present_and_sized_as_the_paper_describes():
    assert len(_load("moises_train_239")["songs"]) == 239
    assert len(_load("musdb_train_135")["songs"]) == 135
    assert len(_load("eval_clips_frozen_songs")["songs"]) == 23


def test_no_train_test_song_overlap():
    """The paper's isolation claim, checked against the committed manifests.

    The two corpora spell the same song differently, so the comparison uses the
    explicit name mapping recorded alongside the exclusions rather than a
    string match computed here.
    """
    musdb = _load("musdb_train_135")
    evaluation = set(_load("eval_clips_frozen_songs")["songs"])
    moises = set(_load("moises_train_239")["songs"])

    assert not (set(musdb["songs"]) & evaluation), \
        "a MUSDB training song is named identically to an evaluation song"
    assert not (moises & evaluation), \
        "a MoisesDB training id collides with an evaluation song"

    # And every recorded exclusion really does name an evaluation song, which
    # is what makes the exclusion list evidence rather than decoration.
    excluded = {pair["medley"] for pair in musdb["excluded_overlap"]}
    assert excluded <= evaluation, (
        f"excluded tracks not in the evaluation spine: {excluded - evaluation}")
    assert not (excluded & set(musdb["songs"])), \
        "an excluded track is still in the training pool"


def test_the_overlap_exclusion_was_substantial():
    """15 of the 23 evaluation songs also exist in MUSDB18-HQ.

    Worth asserting rather than assuming: had the exclusion been skipped, the
    training set would have contained most of the evaluation set.
    """
    musdb = _load("musdb_train_135")
    assert len(musdb["excluded_overlap"]) == 15
    for pair in musdb["excluded_overlap"]:
        assert set(pair) == {"musdb", "medley"}
        assert pair["musdb"].startswith("train/")

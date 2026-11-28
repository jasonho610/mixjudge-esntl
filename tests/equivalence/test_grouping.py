"""Phase 4 equivalence: batch construction and targets, against the source.

Group membership and ordering come from a seeded `random.Random`, whose
Mersenne Twister stream is stable across Python versions, so these comparisons
are exact rather than tolerant.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from mixjudge.curriculum import grouping as G
from mixjudge.curriculum import targets as T

pytestmark = pytest.mark.equivalence

#: The research implementation's group-kind names, which this package renames
#: to say what they are rather than what shape they are.
KIND_FROM_SOURCE = {
    "ladder": G.SEVERITY_GROUP,
    "comp": G.COMPARISON_GROUP,
    "singleton": G.SINGLETON,
}


def _records(golden_grouping):
    return golden_grouping["records"]


def test_severity_rank_matches_source(golden_grouping):
    assert G.SEVERITY_RANK == golden_grouping["sev_rank"]
    assert G.SEVERITY_RANK["clean"] == 0, \
        "clean must be the bottom rung, not outside the ordering"


def test_record_fixture_is_the_one_the_golden_used(golden_grouping):
    assert len(_records(golden_grouping)) == golden_grouping["n_records"]


# ── group construction ──────────────────────────────────────────────────────

@pytest.mark.parametrize("seed,balance", [(0, False), (0, True),
                                          (42, False), (42, True)])
def test_groups_match_source_exactly(golden_grouping, seed, balance):
    """Membership, ordering, kind, and the order of the groups themselves."""
    records = _records(golden_grouping)
    expected = golden_grouping["build_groups"][
        f"seed{seed}|dim_balance={balance}"]

    actual = G.build_groups(records, random.Random(seed),
                            balance_recipes=balance)

    assert len(actual) == len(expected), (
        f"built {len(actual)} groups, source built {len(expected)}")
    for position, (group, want) in enumerate(zip(actual, expected)):
        assert group.kind == KIND_FROM_SOURCE[want["type"]], \
            f"group {position} kind"
        assert list(group.members) == [m["i"] for m in want["members"]], (
            f"group {position} membership or order:\n"
            f"    built:  {G.describe_group(group, records)}\n"
            f"    source: {want['type']} "
            + " -> ".join(
                "clean" if m["recipe"] == "clean"
                else f"{m['recipe']}/{m['severity']}"
                for m in want["members"]))


def test_rediscovered_relations_match_source_exactly(golden_grouping):
    records = _records(golden_grouping)
    for seed in (0, 42):
        want = golden_grouping["rediscovered"][f"seed{seed}"]
        actual = G.rediscover_groups(want["idxs"], records)
        assert [g.kind for g in actual] == [
            KIND_FROM_SOURCE[s["type"]] for s in want["spans"]], seed
        assert [list(g.members) for g in actual] == [
            s["members"] for s in want["spans"]], seed


def test_rediscovery_partitions_the_batch(golden_grouping):
    """A reordering, never a duplication: every index appears exactly once."""
    records = _records(golden_grouping)
    for seed in (0, 42):
        indices = golden_grouping["rediscovered"][f"seed{seed}"]["idxs"]
        groups = G.rediscover_groups(indices, records)
        flat = [i for g in groups for i in g.members]
        assert sorted(flat) == sorted(indices), seed
        assert len(flat) == len(set(flat)), f"seed {seed} duplicated an index"


# ── state identity ──────────────────────────────────────────────────────────

def test_state_identity_matches_source(golden_grouping):
    sample = golden_grouping["state_keys"]["sample_records"]
    assert [list(T.state_identity(r)) for r in sample] == \
        golden_grouping["state_keys"]["recipe_severity"]


def test_post_paper_identities_match_source(golden_grouping):
    """Pinned so this package cannot drift into using one of them."""
    sample = golden_grouping["state_keys"]["sample_records"]
    assert [T.issue_identity(r) for r in sample] == \
        golden_grouping["state_keys"]["issue"]
    assert [list(T.issue_severity_identity(r)) for r in sample] == \
        golden_grouping["state_keys"]["issue_severity"]


def test_the_submitted_identity_is_the_default():
    assert T.STATE_IDENTITY == "recipe_severity"
    assert T.IDENTITY_FUNCTIONS[T.STATE_IDENTITY] is T.state_identity
    assert set(T.POST_PAPER_IDENTITIES) == {"issue", "issue_severity"}


# ── target matrices ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("identity", ["recipe_severity", "issue",
                                      "issue_severity"])
def test_siglip_target_matrix_matches_source(golden_grouping, identity):
    sample = golden_grouping["state_keys"]["sample_records"]
    expected = np.array(golden_grouping["siglip_targets"][identity])
    actual = T.siglip_targets(sample, identity=identity)
    if not np.array_equal(actual, expected):
        pytest.fail(
            f"target matrix differs from the source under {identity!r}.\n\n"
            f"built:\n{T.format_target_matrix(actual, sample, identity)}\n\n"
            f"source:\n"
            f"{T.format_target_matrix(expected, sample, identity)}")


def test_ranking_pairs_match_source(golden_grouping):
    want = golden_grouping["ranking_pairs"]["muddy_tone_song_a"]
    records = want["members"]
    group = G.Group(G.SEVERITY_GROUP, tuple(range(len(records))),
                    records[0]["song_id"], records[0]["segment_start"])

    assert T.severity_ranks(group, records) == want["ranks"]
    assert [list(p) for p in T.ranking_pairs(group, records)] == want["pairs"]

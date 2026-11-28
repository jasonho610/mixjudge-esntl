"""Same-content batch construction: how a training batch is organized.

Paper, Section 3.1:

    To prevent the model from using song or singer identity as a shortcut,
    every training group contains different states of the same clip. A
    severity group contains the clean state and every available severity of
    one recipe, providing severity-order supervision. On the other hand, a
    comparison group contains the clean state and up to seven recipes at the
    same nominal severity, providing issue discrimination.

That first sentence is the whole point. If a batch mixed clips, a model could
separate states by *which song they came from* and never learn what any issue
sounds like. Keeping every group inside one clip removes that shortcut by
construction rather than by regularization.

The submitted configuration builds 12 groups per batch at `ladder_frac=1/3`,
which is Figure 1's four severity groups and eight comparison groups.
"""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass

from mixjudge.curriculum import issues as iss

#: Severity as an ordinal. `clean` is rank 0 — it is the bottom rung of every
#: severity ladder, not a state outside the ordering.
SEVERITY_RANK = {"clean": 0, "mild": 1, "medium": 2, "severe": 3}

#: Group kinds.
SEVERITY_GROUP = "severity"
COMPARISON_GROUP = "comparison"
SINGLETON = "singleton"

#: A comparison group holds the clean state and at most this many recipes.
MAX_COMPARISON_RECIPES = 7

#: A comparison group below this size is dropped. Four members means clean plus
#: three issues — fewer gives too little to discriminate between.
MIN_COMPARISON_MEMBERS = 4

#: Fraction of clips that contribute a severity group rather than a comparison
#: group. One third, which at 12 groups per batch gives Figure 1's 4 and 8.
DEFAULT_SEVERITY_FRACTION = 1 / 3


@dataclass(frozen=True)
class Group:
    """One training group: several states of a single clip.

    `members` are indices into the record list the group was built from, in the
    order the loss terms expect. For a severity group that is the clean state
    first, then the rungs in increasing severity; for a comparison group it is
    the clean state first, then the issue states.
    """

    kind: str
    members: tuple[int, ...]
    song_id: str
    segment_start: object

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def __repr__(self) -> str:
        return (f"Group({self.kind}, {len(self.members)} members, "
                f"clip={self.song_id}@{self.segment_start})")


def clip_key(record: dict) -> tuple:
    """What makes two records the same clip: one song, one segment.

    Groups never cross this boundary.
    """
    return record["song_id"], record.get("segment_start")


def _weighted_shuffle(rng: random.Random, items: list, weights: list) -> list:
    """Weighted random permutation without replacement.

    Efraimidis-Spirakis: key = u ** (1/w), sorted descending. Uses only a
    `random.Random`, so it consumes the same stream as the rest of the builder.
    Any non-positive weight falls back to the bottom of the order.
    """
    keyed = [(rng.random() ** (1.0 / w) if w > 0 else -1.0, it)
             for it, w in zip(items, weights)]
    keyed.sort(key=lambda p: p[0], reverse=True)
    return [it for _, it in keyed]


def build_groups(
    records: list[dict],
    rng: random.Random,
    severity_fraction: float = DEFAULT_SEVERITY_FRACTION,
    balance_recipes: bool = False,
) -> list[Group]:
    """Build one epoch's groups from a corpus.

    Each clip contributes **at most one** group. That invariant is what keeps a
    batch's groups independent: two groups from the same clip would share
    states, and the auxiliary losses would double-count the same constraint.

    A clip with no clean state contributes nothing, because both group kinds
    are defined relative to the clean state.

    Args:
        records: corpus records, each with `song_id`, `segment_start`,
            `recipe`, and `severity`.
        rng: a seeded `random.Random`. Group membership, ordering, and the
            severity-versus-comparison choice all come from this stream, so the
            same seed reproduces the same epoch exactly.
        severity_fraction: probability that a clip contributes a severity group.
        balance_recipes: bias recipe selection toward the rarest recipes by
            inverse frequency, so uncommon ones are not drowned out every
            epoch. The submitted configuration enables this.

    Returns:
        Groups in shuffled order — the shuffle is the last draw from `rng`.
    """
    by_clip: dict = collections.defaultdict(
        lambda: collections.defaultdict(dict))
    for i, record in enumerate(records):
        by_clip[clip_key(record)][record["recipe"]][record["severity"]] = i

    recipe_freq: dict[str, int] = collections.defaultdict(int)
    if balance_recipes:
        for recipes in by_clip.values():
            for name in recipes:
                if name != iss.CLEAN:
                    recipe_freq[name] += 1

    groups: list[Group] = []
    for (song_id, segment_start), recipes in by_clip.items():
        clean_i = recipes.get(iss.CLEAN, {}).get(iss.CLEAN)
        if clean_i is None:
            continue

        if rng.random() < severity_fraction:
            # A severity group needs at least two rungs of one recipe; a single
            # rung carries no ordering to supervise.
            candidates = [(name, by_sev) for name, by_sev in recipes.items()
                          if name != iss.CLEAN and len(by_sev) >= 2]
            if not candidates:
                continue
            if balance_recipes:
                weights = [1.0 / recipe_freq.get(n, 1) for n, _ in candidates]
                name, by_sev = rng.choices(candidates, weights=weights, k=1)[0]
            else:
                name, by_sev = rng.choice(candidates)
            members = [clean_i] + [by_sev[s] for s in
                                   sorted(by_sev, key=SEVERITY_RANK.get)]
            groups.append(Group(SEVERITY_GROUP, tuple(members), song_id,
                                segment_start))
        else:
            severity = rng.choice(list(iss.severities()))
            members = [clean_i]
            names = [n for n in recipes
                     if n != iss.CLEAN and severity in recipes[n]]
            if balance_recipes and names:
                weights = [1.0 / recipe_freq.get(n, 1) for n in names]
                names = _weighted_shuffle(rng, names, weights)
            else:
                rng.shuffle(names)
            for name in names[:MAX_COMPARISON_RECIPES]:
                members.append(recipes[name][severity])
            if len(members) >= MIN_COMPARISON_MEMBERS:
                groups.append(Group(COMPARISON_GROUP, tuple(members), song_id,
                                    segment_start))

    rng.shuffle(groups)
    return groups


def rediscover_groups(indices: list[int], records: list[dict]) -> list[Group]:
    """Recover the groups genuinely present in an arbitrary batch.

    For a batch that was **not** built by `build_groups` — a randomized control,
    say — this finds which severity and comparison relations happen to be
    co-resident, without fabricating any. The auxiliary losses then fire only
    where their constraint really exists, and a state in no relation
    contributes to state matching alone.

    The rule, in order, per clip:

    - a severity group if a clean state plus two or more severities of one
      recipe are present. The recipe with the most present severities wins;
      ties break on the lexicographically first name.
    - otherwise a comparison group if a clean state plus three or more distinct
      recipes at one shared severity are present. The severity with the most
      wins; ties break mild before medium before severe.
    - otherwise every member of the clip becomes its own singleton.

    This mirrors `build_groups`' one-group-per-clip invariant. The returned
    spans **partition** `indices` — a reordering, never a duplication.
    """
    severity_order = {"mild": 0, "medium": 1, "severe": 2}
    by_clip: dict = collections.OrderedDict()
    for i in indices:
        by_clip.setdefault(clip_key(records[i]), []).append(i)

    groups: list[Group] = []
    for (song_id, segment_start), members in by_clip.items():
        clean = [i for i in members
                 if records[i]["recipe"] == iss.CLEAN]
        degraded = [i for i in members if records[i]["recipe"] != iss.CLEAN]
        used: set[int] = set()

        if clean:
            clean_i = clean[0]
            by_recipe: dict = collections.defaultdict(dict)
            for i in degraded:
                by_recipe[records[i]["recipe"]][records[i]["severity"]] = i
            ladders = [(name, by_sev) for name, by_sev in by_recipe.items()
                       if len(by_sev) >= 2]

            by_severity: dict = collections.defaultdict(dict)
            for i in degraded:
                by_severity[records[i]["severity"]][records[i]["recipe"]] = i
            comparisons = [(sev, rr) for sev, rr in by_severity.items()
                           if len(rr) >= 3]

            if ladders:
                most = max(len(by_sev) for _, by_sev in ladders)
                name = sorted(n for n, by_sev in ladders
                              if len(by_sev) == most)[0]
                by_sev = by_recipe[name]
                span = [clean_i] + [by_sev[s] for s in
                                    sorted(by_sev, key=SEVERITY_RANK.get)]
                groups.append(Group(SEVERITY_GROUP, tuple(span), song_id,
                                    segment_start))
                used.update(span)
            elif comparisons:
                best = max(len(rr) for _, rr in comparisons)
                severity = sorted(
                    (s for s, rr in comparisons if len(rr) == best),
                    key=lambda s: severity_order.get(s, 9))[0]
                rr = by_severity[severity]
                span = ([clean_i]
                        + [rr[n] for n in sorted(rr)][:MAX_COMPARISON_RECIPES])
                groups.append(Group(COMPARISON_GROUP, tuple(span), song_id,
                                    segment_start))
                used.update(span)

        for i in members:
            if i not in used:
                groups.append(Group(SINGLETON, (i,), song_id, segment_start))
    return groups


def describe_group(group: Group, records: list[dict]) -> str:
    """One group as a readable line, for inspection and test failures."""
    parts = []
    for i in group.members:
        record = records[i]
        if record["recipe"] == iss.CLEAN:
            parts.append("clean")
        else:
            parts.append(f"{record['recipe']}/{record['severity']}")
    return (f"{group.kind:<10} {group.song_id}@{group.segment_start}: "
            + " -> ".join(parts))


def group_summary(groups: list[Group]) -> dict:
    """Counts and size distribution over a list of groups."""
    by_kind = collections.Counter(g.kind for g in groups)
    return {
        "n_groups": len(groups),
        "by_kind": dict(by_kind),
        "n_clips": len({(g.song_id, g.segment_start) for g in groups}),
        "sizes": dict(collections.Counter(len(g) for g in groups)),
        "n_states": sum(len(g) for g in groups),
    }


__all__ = [
    "SEVERITY_RANK", "SEVERITY_GROUP", "COMPARISON_GROUP", "SINGLETON",
    "MAX_COMPARISON_RECIPES", "MIN_COMPARISON_MEMBERS",
    "DEFAULT_SEVERITY_FRACTION",
    "Group", "clip_key", "build_groups", "rediscover_groups",
    "describe_group", "group_summary",
]

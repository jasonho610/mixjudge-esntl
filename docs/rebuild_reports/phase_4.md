# Phase 4 — Same-content batch construction and target matrices

**Gate result: PASS.**

Group metadata, target matrices, and ranking pairs match the source fixtures
exactly, under four seed-and-balance configurations plus relation rediscovery.

## Files added

| path | what it is |
|---|---|
| `mixjudge/curriculum/grouping.py` | group construction and relation rediscovery |
| `mixjudge/curriculum/targets.py` | state identity, SigLIP targets, ranking pairs |
| `examples/inspect_batch.py` | a batch, and what each group kind supervises |
| `assets/batch_construction.svg` | the figure |
| `data_manifests/` | the four split manifests plus a README |
| `tests/equivalence/test_grouping.py` | 15 comparisons against the golden |
| `tests/unit/test_grouping.py` | 26 structural and split-isolation properties |

## Sources consulted

`scripts/train_structured.py`: `build_groups`, `rediscover_relations_mod`,
`_weighted_shuffle`, `SEV_RANK`, `state_key_recipe_severity`,
`state_key_issue`, `state_key_issue_severity`, and the `siglip_term` closure
inside `main` that builds the `P` matrix.

## Required behaviour, and where it is asserted

| required | where |
|---|---|
| severity group = clean plus ordered strengths of one recipe | `test_severity_groups_are_one_recipe_in_increasing_order` |
| comparison group = clean plus different issues at a shared severity | `test_comparison_groups_share_one_severity_and_distinct_issues` |
| all members from the same clip | `test_no_group_mixes_clips` (25 seeds × 2 balance settings) |
| identity is recipe plus severity | `test_identity_is_recipe_and_severity_together` |
| same identity across clips is positive | `test_same_state_across_clips_is_positive` |
| different recipe or severity stays distinct | same test, both directions |
| clean identity follows the source | `test_clean_identity_needs_no_special_case` |

Against the plan's nine required tests:

| required | where |
|---|---|
| 1. fixed seed reproduces membership and ordering | `test_groups_match_source_exactly`, parametrized over seeds 0 and 42 × balancing on and off |
| 2. no group mixes clips | `test_no_group_mixes_clips` |
| 3. severity groups preserve order | `test_severity_groups_are_one_recipe_in_increasing_order` |
| 4. comparison groups obey size and identity rules | `test_comparison_groups_respect_their_size_bounds`, `test_comparison_groups_share_one_severity_and_distinct_issues` |
| 5. short groups only for documented reasons | `test_short_comparison_groups_are_dropped_not_emitted`, `test_a_clip_without_a_clean_state_contributes_nothing` |
| 6. golden SigLIP target matrix matches | `test_siglip_target_matrix_matches_source`, all three identity rules |
| 7. golden ranking pairs match | `test_ranking_pairs_match_source` |
| 8. no train/test song overlap in the manifests | `test_no_train_test_song_overlap`, `test_the_overlap_exclusion_was_substantial` |
| 9. matrix failures print a labelled matrix | `targets.format_target_matrix`, called from `pytest.fail` rather than comparing raw arrays |

## One finding worth recording

**Fifteen of the twenty-three evaluation songs also exist in MUSDB18-HQ**, and
all fifteen are in the recorded exclusion list. MUSDB18-HQ contains 46 MedleyDB
tracks, so had the exclusion been skipped, the training set would have
contained most of the evaluation set. That is now asserted rather than assumed:
`test_the_overlap_exclusion_was_substantial` checks the count and the shape of
each recorded pair, and `test_no_train_test_song_overlap` checks that every
excluded track really does name an evaluation song and really is absent from
the training pool.

The comparison uses the explicit name mapping committed alongside the
exclusions, not a string match computed at test time — the two corpora spell
the same song differently (`train/Alexander Ross - Goodbye Bolero` against
`AlexanderRoss_GoodbyeBolero`), and a heuristic match would be the kind of
thing that silently stops working.

## Naming changes

The source's group kinds are `ladder` and `comp`. This package calls them
`severity` and `comparison`, which is what the paper calls them and what they
are. The equivalence suite maps between the two explicitly rather than assuming
the rename is cosmetic.

`state_key_recipe_severity` became `state_identity`, and the two post-paper
ablation keys are exposed as `issue_identity` and
`issue_severity_identity` with `POST_PAPER_IDENTITIES` naming them as
ablations. They are included deliberately: pinning them is what stops this
package from silently adopting one, and a reader who meets `--siglip-target
issue` in the research repository should be able to find out what it means.

## Deviations from the plan

**The figure is SVG, not PDF.** The plan specifies
`assets/batch_construction.pdf`. SVG renders inline on GitHub, is diffable, is
a few kilobytes rather than a binary blob, and adapts to a dark theme — all of
which matter more here than PDF's print fidelity. The compliance scan permits
both.

**Split manifests were added, which the plan did not list.** Phase 4's eighth
required test asks for "no train/test song overlap in supplied fixture
manifests", which cannot be checked without supplying them. Four were copied
from the research repository's `data_manifests/`. They hold song identifiers
only — titles and dataset UUIDs, no audio — so they redistribute nothing
licensed, and they are what makes the paper's isolation claim auditable without
the corpora.

## Unresolved items

**The paper's per-corpus counts differ from the pool sizes**, and the
difference is explained rather than reconciled. The paper reports 236 MoisesDB
and 134 MUSDB18-HQ songs; the manifests hold 239 and 135. The pools are what
was *available* after the overlap exclusion, while the paper's counts are what
survived generation — a song yielding no retained state contributes nothing.
This is recorded in `data_manifests/README.md`. Confirming the exact
three-and-one-song difference needs the generation records, which live on the
GPU server.

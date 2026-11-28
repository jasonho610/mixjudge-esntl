# Phase 7 — Issue evidence and menu selection

**Gate result: PASS.**

The public implementation chooses the **same candidate** as the research
implementation, under both policies the paper reports, and reproduces its issue
evidence, the whole menu ordering, and the grading.

## Files added

| path | what it is |
|---|---|
| `mixjudge/inference/evidence.py` | `e_i(A)` and the two policies |
| `mixjudge/inference/menu_selection.py` | the 31-candidate menu, selection, grading |
| `mixjudge/inference/distance.py` | `D`, the acoustic distance |
| `tests/fixtures/golden/selection.json` | the whole menu scored by the real model |
| `examples/score_issues.py` | evidence for one state |
| `examples/select_candidate.py` | the menu, ranked and graded |
| `docs/INFERENCE.md`, `docs/LIMITATIONS.md` | documentation |
| `tests/equivalence/test_inference.py` | 22 comparisons against the source |
| `tests/unit/test_inference.py` | 42 contract and arithmetic properties |

## Sources consulted

`scripts/eval4_common.py` (`all_criteria`, `per_anchor_scores`, `embed_panel`,
`bell_hz_for`, `D_wet`), `scripts/eval_dry2wet.py` (`CHAIN`, `apply_chain`,
`mel_dist`), and `scripts/eval4d_selection.py` (`build_grid`, `COMBOS`,
`CRITERIA`, `RECOVERY_CLIP`, and the per-clip selection and recovery block).

## The verification

Two layers, because the checkpoint-free half is worth being able to check
without a 2.5 GB download.

**Without weights** — all 16 tests pass, including the strongest available
checks:

- the menu is exactly 31 candidates: 1 + 18 + 12, matching the paper's count;
- every rendered candidate is **bit-identical** to the research
  implementation's (SHA-256, under the pinned DSP versions);
- all 31 candidate distances agree to **1e-6**;
- all four research aggregates — `mean_margin`, `margin`, `mean`, `maxfault` —
  agree to **1e-9**, including the collapse behaviour when there is no clean
  reference.

**With the released checkpoint** — 6 further tests, end to end: render 31
candidates, score each with the trained model, aggregate, select, then grade.

| quantity | result |
|---|---|
| candidate similarities | within 5e-06 of the source |
| all four aggregates, per candidate | within 5e-06 |
| **the selected candidate, both policies** | **identical** |
| the whole menu ordering | identical, ties within tolerance |
| distance of pick, closer, recovery, oracle rank | identical |

## The structural guarantee, enforced not trusted

The experiment only means anything if the professional version is genuinely
hidden until after the pick. So the API makes it structural:

- `select` takes **aggregates and nothing else**;
- `aggregate_menu` takes evidence and a policy, no audio;
- a fresh `Selection` has `distances == {}` and `oracle is None`, and
  `distance_of_pick` raises;
- distances exist only after `grade`, which runs afterwards.

`test_selection_cannot_see_the_professional_version` asserts this **on the
function signatures**, so a future parameter cannot quietly open a channel to
the reference without failing the suite.

## What the goldens do and do not show

Worth stating plainly, because it would be easy to read the selection golden as
a quality result. It is not one.

On these synthetic fixtures the trained model performs **badly**. Issue
evidence is dominated by `too_loud` and `harsh` whatever was injected; in the
selection golden every policy picks a candidate *further* from the stand-in
professional version than no edit (recovery −1.5 to −7.4), and the
true-closest candidate ranks 30th of 31.

That is what an out-of-distribution input looks like. The fixtures are harmonic
stacks and band noise; the paper's `R_med` of .665 is measured on 88 real
raw/professional vocal pairs. These goldens pin the **code path** — that the
public implementation computes what the research implementation computes — and
nothing about the model's judgment. Both the golden's own `note` field, the
test's class docstring, `docs/INFERENCE.md`, and the two example scripts say so
in those words.

## Tests executed

```
$ .venv/bin/python -m pytest tests/equivalence/test_inference.py
16 passed, 1 skipped       # skip = the 6 end-to-end tests need the weights

$ MIXJUDGE_CLAP_CKPT=... MIXJUDGE_MODEL_CKPT=... \
    .venv-model/bin/python -m pytest tests/equivalence/test_inference.py
21 passed, 1 skipped

$ .venv/bin/python -m pytest tests/unit/test_inference.py
42 passed in 2.56s

$ .venv/bin/python examples/score_issues.py --smoke
score_issues: ok (evidence arithmetic; weights not required)
$ .venv/bin/python examples/select_candidate.py --smoke
select_candidate: ok (31 candidates rendered, selected, graded; weights not required)
```

Against the plan's nine required tests:

| required | where |
|---|---|
| 1. golden issue similarities match | `TestEndToEndSelection::test_candidate_similarities_match_the_source`, plus Phase 6's `test_issue_similarities_match_the_source` |
| 2. clean-relative subtraction matches exactly | `test_the_papers_policies_are_the_clean_relative_pair`, `test_all_four_aggregates_match_the_source` (1e-9) |
| 3. mean and max use the submitted issue set and ordering | `test_evidence_uses_the_full_panel_in_order`, `test_a_partial_panel_is_refused` |
| 4. candidate ordering and pick match the frozen example | `test_the_same_candidate_is_chosen`, `test_candidate_ordering_matches_the_source` |
| 5. duplicate selections can reuse one audio file | `test_duplicate_candidates_can_share_one_audio_buffer` |
| 6. candidate order does not change results | `test_selection_is_independent_of_candidate_order`, `test_ties_break_deterministically_by_name` |
| 7. selection never reads professional audio | `test_selection_cannot_see_the_professional_version` |
| 8. malformed or missing candidates fail actionably | `test_build_menu_rejects_empty_audio`, `test_grading_rejects_a_menu_that_does_not_match_the_selection`, `test_selection_rejects_an_unknown_policy_and_an_empty_menu` |
| 9. CLI identifies score direction and policy | both examples print the policy by name and "lower is less problematic"; `select_candidate` additionally prints the chance floors |

## Two decisions

**A partial issue panel is refused, not tolerated.** A mean over nine issues
is not the paper's mean evidence, and silently computing one would produce a
number that looks like a result. `require_full_panel` raises and names what is
missing.

**The restricted panel is deliberately not implemented.** The research
implementation can drop `too_wet` and `over_compressed` from the selection
panel — those two measure real taste choices professional processing itself
makes, so they can dominate a max-based selection in the wrong direction. The
paper's reported policies do not use it, so this package does not carry it, and
`test_the_excluded_dims_are_recorded_but_not_applied` asserts the absence so
the omission reads as a decision rather than an oversight.

## Unresolved items

**The end-to-end golden covers one clip, not 88.** The paper's menu-selection
numbers are medians and rates over 88 real raw/professional pairs, which cannot
be redistributed. The golden therefore pins per-clip mechanics exactly, and
`summarize` is tested on hand-constructed selections instead. Reproducing the
paper's `C`, `ρ_menu`, and `R_med` requires MedleyDB and the research
repository's evaluation harness; this package is not an attempt to replace it.

## Deviations from the submitted implementation

**Naming.** `problemness` is gone entirely — it appears nowhere in the paper.
`mel_dist` → `acoustic_distance`, `build_grid` → `build_menu`, `D_wet` →
the same `acoustic_distance`. The research keys are still reachable through
`all_aggregates` and mapped by `RESEARCH_KEYS`, so a published result file can
be cross-read.

**`render_cache` is dropped.** The research implementation memoizes candidate
renders to disk, since 88 clips × 31 candidates × ~20 arms is a lot of
repeated DSP. Irrelevant at this scale and it would add a cache-invalidation
surface to a reference implementation.

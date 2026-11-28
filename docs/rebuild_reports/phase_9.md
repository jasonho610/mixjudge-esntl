# Phase 9 — Release candidate and independent review

**Gate result: PASS WITH TODO.**

The release candidate and its manifest are built and verified. The TODO is the
one step I cannot legitimately perform: I am not independent of my own work, so
the independent review is unexecuted.

## Files added

| path | what it is |
|---|---|
| `RELEASE_MANIFEST.json` | a hash for everything a reader depends on |
| `scripts/build_release_manifest.py` | generates it, with `--check` |

## The manifest

21 files hashed across seven categories, plus three recorded checkpoint
hashes:

```
$ python scripts/build_release_manifest.py
  version 0.1.0 at df0c15a679ed
  configs              2 file(s)
  golden_fixtures      8 file(s)
  contract             1 file(s)
  fixture_generator    1 file(s)
  split_manifests      4 file(s)
  legal                3 file(s)
  figures              2 file(s)
  checkpoints          3 recorded (hashes only)
```

Against the plan's five required categories:

| required | in the manifest |
|---|---|
| checkpoint | `checkpoints.files` — three SHA-256 values, recorded from the research repository's archive record rather than computed, since the weights are not in this repository |
| configs | both copies of `curriculum.yaml`, which `--check` also proves identical |
| golden fixtures | all eight, plus the contract manifest and the fixture generator |
| demo audio | **empty, with the reason recorded.** The research repository's demo audio is MedleyDB-derived and CC BY-NC-SA; every fixture here is synthesized instead |
| headline result sources | the three `aggregates.json` paths the paper's tables draw from, with a note that their keys are not the paper's symbols |

`--check` compares everything except the git block, which moves with every
commit.

## The independent review — prepared, not performed

The plan asks that someone answer five questions **from the public repository
alone**, and that the answers then be compared against the manuscript. I
verified the repository contains an unambiguous answer to each, and checked
each against the paper's own words — but the reviewer must be someone other
than the person who wrote the answers, so this is a preparation, not the
review.

### 1. What is the curriculum?

**Repository**: `README.md` § The curriculum, `docs/CURRICULUM.md`,
`configs/curriculum.yaml`. Eleven issue labels plus clean; the first ten form
five opposite pairs; `masking` has no named opposite; 18 heuristic recipes at
mild, medium, severe; mono, with stereo and phase excluded for stated reasons.

**Paper §2**: "The curriculum covers 11 issue labels plus *clean*… The first 10
labels form 5 opposite pairs. *Masking* has no explicitly named opposite in
text vocabulary, so we do not force a twelfth symmetric label… The curriculum
contains 18 heuristic recipes."

**Agrees.**

### 2. What constitutes a positive SigLIP pair?

**Repository**: `mixjudge/curriculum/targets.py` (`STATE_IDENTITY =
"recipe_severity"`), `docs/MODEL_AND_LOSSES.md`,
`mixjudge/losses/state_matching.py`. Same recipe **and** same nominal
severity, **including across different clips**; everything else negative.

**Paper §3.1**: "Audio state and caption pairs sharing the same recipe and
nominal severity are positive, including pairs from different clips; all other
pairs are negative."

**Agrees**, including the across-clips clause, which the repository flags as
load-bearing in three places and asserts in
`test_same_state_across_clips_is_positive`.

### 3. What does each auxiliary loss teach?

**Repository**: one module per term, each carrying the paper's equation in its
docstring, plus `docs/MODEL_AND_LOSSES.md`.

| term | what the repository says it teaches |
|---|---|
| `L_rank` | severity order, over every ordered pair in a severity group, clean included |
| `L_sel` | which issue is present — the injected issue's clean-relative rise must exceed every other issue's by 0.05 |
| `L_opp` | which way a fault points — the correct pole must outscore its opposite by 0.10; `masking` excluded |

**Paper §3.1**: `L_sel` and `L_opp` are introduced "to enhance semantic
discrimination among issues", with Equations 2 and 3 as stated and "*Masking*
is omitted from this loss due to its lack of the opposite label"; `L_rank` is
"severity-order supervision… every ordered pair in a severity group, including
clean-to-degraded comparisons".

**Agrees.**

### 4. What does issue evidence mean?

**Repository**: `docs/INFERENCE.md`, `mixjudge/inference/evidence.py`,
`README.md`. `e_i(A) = s(A, q_i) − s(A, q_0)`; clean-relative, for comparing
versions of the same clip; **not** a probability and **not** a cross-song
quality meter; lower aggregate is better, so both policies minimize.

**Paper §4.3**: "For candidate A, let q_0 denote the clean-state description.
The evidence for issue i is e_i(A) = s(A, q_i) − s(A, q_0)… Each policy
selects the candidate with the lowest aggregate value."

**Agrees.** The "not a probability, not a cross-song meter" framing is the
repository's own scoping; it is not contradicted by the paper and follows from
the paper's claim being scoped to comparison within a clip.

### 5. What does menu selection demonstrate, and not demonstrate?

**Repository**: `docs/INFERENCE.md` § What this demonstrates,
`docs/LIMITATIONS.md`, `README.md` § What this does and does not establish.
Demonstrates that evidence trained on synthetic degradations transfers to
ordering real processing outcomes against a held-out professional version. Does
**not** demonstrate optimality (the target is one realization), continuous
optimization (the menu is fixed, bounded, one-shot), or interactive readiness.

**Paper §4.3 and §5.2**: "Although the professional version is one realization
rather than a uniquely best mix, approaching it tests whether the learned issue
evidence transfers beyond synthesized curriculum states"; "these results
suggest that the learned judgment is not limited to recognizing synthetic
degradations".

**Agrees**, and the repository is more explicit than the paper about the
continuous-optimization boundary — deliberately, since the research archive
contains such experiments and the plan asks for the distinction to be stated.

## Ambiguities found and repaired

Three, all found while writing the answers above rather than by a reviewer:

1. **The architecture figure contradicted the paper** on what fusion-only
   trains: it omitted SigLIP's scale and bias, and omitted "and their
   projections" from the adapted scope. Corrected in Phase 8.
2. **`docs/LIMITATIONS.md` quoted a wrong per-axis range** (.885–.989 instead
   of .836–.989). Corrected against `aggregates.json`.
3. **Nothing stated that the fixtures are out of distribution**, so a reader
   running `examples/select_candidate.py` would have seen the model pick worse
   than no edit with no explanation. Now said in the golden's own `note` field,
   the test docstring, `docs/INFERENCE.md`, and both example scripts.

## The remaining TODO

**A genuinely independent reader has not reviewed this.** I wrote both the
answers and the documents they are drawn from, so my checking them against the
paper is a consistency check, not independent verification. What is still
needed is someone with no context answering the five questions from the
repository alone — either a person or a clean-context agent — so that any place
where the repository reads clearly *to its author* but not to a stranger gets
caught.

That is the one plan step not executed, and the final gate should not be called
until it is.

## Final-gate status

| condition | status |
|---|---|
| all phase reports PASS or approved PASS WITH TODO | 8 PASS, Phase 0 PASS WITH TODO (since resolved in Phase 6), Phase 9 PASS WITH TODO |
| source-to-public equivalence tests pass | yes — 313 without weights, 345 with |
| every README command passes in a clean environment | yes — verified on a fresh clone with floating dependencies |
| licensing and attribution approved | MIT chosen and applied; `NOTICE` complete. **Author sign-off outstanding** |
| checkpoint and fixtures accessible | yes — the archive is public and all three hashes verify |
| no private data or paths | yes — compliance scan clean across 95 files |
| independent reviewer reconstructs the claims | **not performed** |

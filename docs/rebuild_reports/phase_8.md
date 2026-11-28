# Phase 8 — Documentation, examples, and clean-environment audit

**Gate result: PASS.**

A machine with nothing but this repository installs it, runs every README
command, and passes the full suite.

## The audit

Performed on a fresh `git clone` into `/tmp`, with a new virtualenv, **no
access to the research repository** (`MIXJUDGE_SOURCE` unset), and **floating
dependency versions** rather than the pinned ones.

```
$ git clone <repo> /tmp/mj_clean && cd /tmp/mj_clean
$ python -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"
$ PYTHON=.venv/bin/python ./scripts/self_test.sh
...
all stages passed
```

| plan requirement | result |
|---|---|
| 1. fresh environment from the public repository only | 93 tracked files, 1.7 MB; nothing else needed |
| 2. source repository disconnected | `MIXJUDGE_SOURCE` unset; the two source-dependent contract checks report SKIP rather than silently passing |
| 3. every README command verbatim | all five examples plus `pip install -e .` and `pytest -q` |
| 4. full CPU suite | **313 passed, 32 skipped** |
| 5. scan for private paths, secrets, raw data, large files | clean, all seven categories |
| 6. every repository link verified | no broken internal links; all five external links return 200 |
| 7. demo fixtures legally redistributable | 25 synthetic signals, zero bytes of corpus audio |
| 8. release artifact hashes | Phase 9 |

**The 32 skips are all deliberate and all explain themselves**: 30 need the
released checkpoints, and 2 are the sample-hash comparisons.

## The fallback path was exercised for real

This is what the floating-version audit was for. The clean environment
resolved numpy 2.5.5, scipy 1.18.1, and pedalboard 0.9.26 against a freeze at
2.4.6 / 1.17.1 / 0.9.23, and the suite behaved exactly as designed:

```
SKIPPED tests/equivalence/test_recipes.py:121: DSP versions differ from the
  freeze, so sample hashes are not comparable (numpy: frozen 2.4.6 != here
  2.5.5; pedalboard: frozen 0.9.23 != here 0.9.26; scipy: frozen 1.17.1 !=
  here 1.18.1); the decision and measurement checks still apply
```

The bit-exact check stepped aside and named the versions responsible, while
the accept/reject decisions, the reason strings, and all 13 acoustic
measurements per case still ran and still passed across all 117 recipe cases.
So a reader on current versions gets a real equivalence result, and a
maintainer on the pinned versions gets the stronger one.

## A real bug, caught by integration testing

`tests/integration/` walks complete paths instead of checking single
functions, and the first one found a genuine defect.

`full_objective` takes a `batch_index` mapping record indices to embedding
rows, for the case where groups index a corpus rather than the batch. It used
that mapping for the embeddings — and then read the records with the
**unmapped** index. The result is an `IndexError` on a real corpus, and
silently correct behaviour whenever the mapping is the identity.

Every Phase 5 test used the identity mapping, so the whole equivalence suite
passed over it. This is the failure mode the plan's integration layer exists
to catch, and it did. Fixed by resolving group members to batch rows once and
reading everything through that.

## `self_test.sh` was auditing the wrong environment

The script ran bare `python`, which resolved to whatever was on `PATH` rather
than the interpreter the package was installed into. `pip check` was therefore
reporting conflicts in an unrelated Anaconda environment — a stage that would
have failed in CI for reasons having nothing to do with this package.

It now resolves its interpreter through `sys.executable`, prints it, and
refuses to continue unless `mixjudge` is importable by it:

```
== interpreter
/tmp/mj_clean/.venv/bin/python
python 3.13.14
mixjudge 0.1.0 from /tmp/mj_clean/mixjudge/__init__.py
```

## The figures were wrong, and were redrawn

Both were rasterized and inspected rather than assumed correct, after the
author flagged them. The first versions had real defects:

- the architecture diagram routed four dashed difference arrows through a
  24-pixel gap, producing an unreadable tangle, and the difference boxes fed
  nothing visible into the fusion network;
- a caption was clipped behind the score box;
- `→` and the combining tilde in `h̃` both rendered as missing-glyph boxes;
- neither figure had a legend.

Redrawn as a single left-to-right flow with the five concatenated slots shown
as one labelled stack — which removes the arrow tangle entirely, because the
differences *are* rows of the concatenation rather than a side path. Both now
carry a legend, use only ASCII-safe glyphs, and were re-checked against the
paper: the training-scope caption was corrected to include SigLIP's scale and
bias under fusion-only, and "and their projections" under adapted, both of
which the first version omitted.

## Documentation

| file | covers |
|---|---|
| `README.md` | claim, scope, results table with chance floors, checkpoints, datasets, limitations, citation |
| `docs/README.md` | the index, including a phase-by-phase gate table |
| `docs/CURRICULUM.md` | issues, captions, anchors, the evaluation query pool |
| `docs/RECIPES.md` | the 18 recipes, the six non-obvious ones, the loudness policy |
| `docs/MODEL_AND_LOSSES.md` | architecture, objective, the normalization deviation |
| `docs/INFERENCE.md` | evidence, menu selection, what it does not demonstrate |
| `docs/LIMITATIONS.md` | what the paper does not establish |

Every per-issue number quoted in `LIMITATIONS.md` was checked against
`artifacts/core_eval/aggregates.json` in the research repository rather than
transcribed; one figure was wrong on first writing (the per-axis range, given
as .885–.989 instead of .836–.989) and was corrected.

## Unresolved items

1. **The model path needs network on first use.** `laion-clap` fetches the
   RoBERTa tokenizer from Hugging Face when the text tower is first built. The
   plan asks for a suite that runs without network "after dependencies and
   checkpoint are cached" — which this satisfies — but a genuinely offline
   first run of the model tests will fail. The 313 tests that do not need
   weights are fully offline.
2. **CI has not run.** The workflow is committed and invokes the same
   `self_test.sh`, but no push has triggered GitHub Actions yet. The clean
   clone audit is the local equivalent.

## Deviations from the plan

**`self_test.sh` gained three stages** the plan did not list: an interpreter
check, a generated-files check (`build_curriculum_config.py --check`,
`build_contract_manifest.py --check`), and the contract check. Each catches a
class of drift that would otherwise reach a reader — a stale config, a
regenerated golden nobody re-pinned.

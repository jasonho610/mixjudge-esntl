# The vocal-mix curriculum

Paper, Section 2. This document covers the vocabulary and the language;
[`RECIPES.md`](RECIPES.md) covers the signal processing that realizes it.

## Terms

| term | meaning |
|---|---|
| **clip** | a 10-second vocal-and-backing excerpt |
| **issue** | an audible problem, named in words |
| **recipe** | signal processing that instantiates an issue |
| **state** | one processed version of a clip |

The backing is the sum of all non-vocal sources. Keeping the problem to a
vocal and its backing is what makes the synthetic degradations controlled while
leaving a meaningful source-context relationship intact.

## The eleven issues, plus clean

```python
from mixjudge.curriculum import issues

issues.issues()        # the 11, in panel order
issues.states()        # the 11 plus 'clean'
issues.severities()    # ('mild', 'medium', 'severe')
```

| axis | pair |
|---|---|
| level | `too_loud` ↔ `too_quiet` |
| body | `muddy` ↔ `thin` |
| brightness | `harsh` ↔ `dull` |
| space | `too_wet` (excessive reverberation) ↔ `too_dry` (insufficient) |
| dynamics | `over_compressed` ↔ `under_compressed` |
| interaction | `masking` — the backing obscures the vocal |

The labels use common mixing terminology and span level, tone, space,
dynamics, and source interaction, reflecting the perceptual features studied
in multitrack music mixtures.

**Two things not to misread.** `clean` denotes no injected problem, not a
universally optimal mix. And the eleven issues form a teaching vocabulary, not
an exhaustive account of mixing quality — a mix can be bad in ways this
curriculum cannot name.

### Why `masking` has no opposite

The first ten labels form five opposite pairs. `masking` has no explicitly
named opposite in text vocabulary, so the paper declines to force a twelfth
symmetric label. This is load-bearing in three places, and in all three the
absence is the correct behavior rather than a gap:

- `opposite_of("masking")` returns `None`;
- the opposite-issue loss skips `masking` entirely; and
- `slot_swap_negatives("masking")` produces no `direction_swap`.

### What is excluded, and why

States are **mono**, which keeps construction and modeling complexity down and
excludes stereo-width issues outright. **Phase** is omitted for a different
reason: the available public stems do not preserve the multi-microphone
relationships that constructing a realistic phase problem would require.

## Panel order is load-bearing

`issues.issues()` returns the issues in a fixed order, and that order is the
order of the issue-anchor panel. Every per-issue score vector is indexed by it,
so reordering it silently changes what issue evidence reports. It is pinned by
an ordered comparison against the frozen golden.

## Captions

Every retained state gets a template-generated caption. The grammar is:

```
CAPTION := The [subject] [is|sounds] [optional degree] [quality] [optional scope]
```

After the issue and severity are chosen, the generator samples the subject, the
degree word, the quality phrase, and the scope from a fixed lexicon. Nothing is
model-written.

```python
from mixjudge.curriculum import captions

captions.captions_for_state("muddy", "vocal", severity="severe", seed=0)
# [Caption(text='The voice sounds completely muddy in the low mids.',
#          qualified=True), ...]
```

Taking `muddy_tone` as the paper's own example: the recipe requires the
vocal's low-mid energy ratio to exceed an eligibility threshold, boosts the
low-mid region according to severity, and normalizes the loudness of the
affected source. One accepted severe state may pair that audio with *"The
voice sounds completely muddy in the low mids."*

### The rules the generator enforces

| rule | what it means |
|---|---|
| subject | always the guilty party, always present |
| degree | appears only for a severity-specific caption |
| negation | never used anywhere |
| quality | phrases are issue-exclusive — no phrase appears under two issues |
| negatives | only ever produced by swapping one slot of a valid positive |
| scope | limited to factually safe band phrases |

Two of these have consequences worth spelling out.

**The subject is always the vocal** for a corpus record, regardless of which
stem the DSP actually touched. `masking_static` boosts a competing *backing*
stem, and the caption still names the vocal: the caption describes the audible
problem with the vocal, not the signal path that produced it.

**Only the first two quality phrases of each issue take a degree word.** They
are plain adjectives; the later entries are standalone phrases. "Slightly
muddy" is English, "slightly blasting over the band" is not, so when a degree
word is drawn the pool narrows to the first two. `Caption.qualified` records
which branch was taken.

### Determinism

Two independent mechanisms, because the two call sites need different things.

`captions_for_state` seeds a local `random.Random` from
`"{issue}|{subject}|{obj}|{severity}|{seed}"`. The variants therefore depend
only on those five values — no global RNG, no iteration order.

`caption_for_record` goes further: it derives both the generator seed and the
choice among variants from an MD5 of the record's own identifying fields
`(song_id, recipe, dimension, severity, segment_start)`. So regenerating a
corpus reproduces its captions exactly, and the caption for one record never
depends on how many records came before it. It reads no audio and runs no DSP.

### Subject naming

The research implementation calls the two subjects `figure` (vocal) and `bed`
(backing), and those literals are part of the RNG seed string — renaming them
would change every caption. This package accepts the paper's words, `vocal` and
`backing`, and normalizes them before seeding. Both spellings work and produce
identical text, which is asserted directly in the test suite.

## Issue anchors

One fixed, degree-neutral sentence per issue:

```python
issues.anchors()["muddy"]   # 'The lead vocal sounds muddy.'
issues.clean_anchor()       # the q_0 that issue evidence subtracts
```

Anchors exist because batch-sampled captions vary and cannot be relied on to
cover every issue in a given batch. The selectivity and opposite-issue losses
need a *stable* comparison axis, and issue evidence needs a fixed query panel.
Anchors follow the same caption template but take no degree modifier, so they
carry no severity language at all — asserted in the test suite against the
degree lexicon.

## Evaluation query sentences

A separate pool: one canonical sentence per issue and severity, plus clean,
source-agnostic ("the instrument"), constant across runs, with no variant
selection.

```python
issues.eval_template("muddy", "severe")
```

**Keeping the two pools apart is load-bearing, not stylistic.** The research
implementation records an incident that proves it: an evaluation pool whose
query text had been copied verbatim from the training captions measured
in-distribution recall for one checkpoint and out-of-distribution
generalization for another. The apparent capability collapse — 0.841 against
0.0 — was a metric artifact; with caption-system-independent query text both
checkpoints scored about 0.049. If you write a new query pool, do not source it
from `mixjudge.curriculum.captions`. The test suite asserts the two pools are
disjoint.

## Where the data lives

The vocabulary is in `mixjudge/curriculum/curriculum.yaml`, mirrored at
[`configs/curriculum.yaml`](../configs/curriculum.yaml) for reading. Both are
**generated** by `scripts/build_curriculum_config.py` from
`tests/fixtures/golden/curriculum.json`, which was frozen from the research
implementation. Do not hand-edit either: change the source, re-freeze the
golden, and regenerate. `scripts/build_curriculum_config.py --check` fails if
the two copies drift apart or away from the golden.

## Try it

```bash
python examples/generate_caption.py --issue harsh --negatives
```

# MixJudge: architecture and objective

Paper, Section 3. [`CURRICULUM.md`](CURRICULUM.md) covers what the model is
trained on; this covers the model and what it is trained with.

## The architecture

MixJudge receives four things: the backing `b`, the vocal `v`, their blend `m`,
and a text description `q` naming the issue to judge.

CLAP's audio encoder maps the three audio inputs to `h_b`, `h_v`, and `h_m`. A
learnable **role embedding** is added to each — `h̃_r = h_r + e_r` — so the
network knows which audio position each embedding came from. A fusion network
`F` then forms the state embedding:

```
z_A = norm F([h̃_b, h̃_v, h̃_m, h̃_v − h̃_b, h̃_m − h̃_b])
```

CLAP's text encoder maps `q` to a normalized `z_q`, and the judgment is a
cosine similarity:

```
s(A, q) = z_Aᵀ z_q
```

**Why the difference features.** The two subtractions expose how the vocal and
the resulting blend relate to the backing. A vocal that is *too loud* is not
loud in isolation — it is loud relative to what it sits against, and
`h̃_v − h̃_b` is where that relation is available to the network directly rather
than having to be inferred from three absolute embeddings.

**Shape.** The fusion network takes 2560 dimensions (five 512-dimensional
slots) through 2048- and 1024-unit GELU layers with 0.1 dropout, to 512.

### Two training scopes

| arm | what trains |
|---|---|
| **fusion-only** | the fusion network, the role embeddings, and SigLIP's scale and bias. Both CLAP encoders stay frozen. |
| **adapted** | the above, plus the final HTSAT stage, the final two RoBERTa layers, and their projections. |

The paper reports both. `adapted` is the headline result.

### A naming trap

The research implementation's `fuse_embeddings(h_s, h_x, h_m)` takes
`(backing, vocal, blend)`: `role_sub` marks the **backing** and `role_stem`
marks the **vocal**. Its docstring still says "submix" and "stem". This package
uses the paper's names throughout — if you are cross-reading the two, check
which slot you are looking at.

## The objective

```
L = L_sig + .3 L_rank + .1 L_sel + .1 L_opp
```

```python
from mixjudge.losses.objective import full_objective, WEIGHTS

breakdown = full_objective(audio_embeddings, text_embeddings, anchor_scores,
                           records, groups)
breakdown.terms        # each term, unweighted
breakdown.weighted()   # each term after its weight
breakdown.total
breakdown.check_decomposition()   # raises unless total == the weighted sum
```

The weights and margins were set heuristically. The research repository
discloses that 0.3/0.1/0.1 are **not test-independent**: they were
grid-selected on a since-retired corpus, and every later decision to retain
them was made while viewing frozen test-corpus results.

### `L_sig` — state matching

A pairwise sigmoid loss over every audio-caption pair in the batch. Pairs
sharing the same recipe and nominal severity are positive, **including pairs
from different clips**; everything else is negative.

That phrase is what makes this more than a diagonal objective. Under
diagonal-only InfoNCE, two clips rendered with `muddy_tone` at `medium` would
be negatives of each other — the objective would actively push apart two states
the curriculum considers identical. A sigmoid over independent pairs can mark
both positive, and that is what pushes the model toward the issue and away from
the song.

`infonce_loss` is also provided, as the paper's Table 2 control. Its finding is
worth knowing: InfoNCE beats plain `L_sig` on most critic-exam measures while
transferring *worse* to menu selection.

### `L_rank` — severity ordering

```
L_rank = softplus[ −{ s(A_i^{s2}, q_i) − s(A_i^{s1}, q_i) } ],   s2 > s1
```

Over every ordered pair in a severity group, clean-to-degraded included — which
is why `clean` carries severity rank 0 rather than sitting outside the
ordering. Only differences matter, so a clip's own baseline cannot affect it.

### `L_sel` — issue selectivity

```
Δ_j = s(A_i^s, q_j) − s(A^0, q_j)
L_sel = ReLU[ 0.05 − Δ_i + max_{j≠i} Δ_j ]
```

When a state carries issue `i`, the score for `i` must rise *more than any
other issue's*, by at least 0.05. Note this is about which score **moved**,
measured against the same clip's clean state — a stronger and fairer demand
than "the right issue scores highest", because clips have different baselines.

### `L_opp` — opposite-issue discrimination

```
L_opp = ReLU[ 0.10 − s(A_i^s, q_i) + s(A_i^s, q_ī) ]
```

The correct pole must outscore its opposite by 0.10. This is what separates
*too loud* from *too quiet*: both describe a level problem, both are phrased
almost identically, and a model that has only learned "something is wrong with
the level" scores them alike.

Unlike selectivity, this is not clean-relative — it compares two scores on the
same state, so the baseline cancels without a subtraction.

**`masking` is omitted**, for lack of an opposite label. A `masking` state
contributes exactly zero rather than raising an error.

### Why the anchors, not the captions

All three auxiliary terms score against the fixed, degree-neutral **issue
anchors**, never the batch's sampled captions. Batch-sampled text varies and
does not guarantee coverage of every issue in a given batch, so the anchors
provide a stable comparison axis. See [`CURRICULUM.md`](CURRICULUM.md).

## Normalization: where the code and the printed equations differ

This is the one place a faithful reference implementation has to make a choice,
so it is stated rather than buried.

Equations 2, 3, and 4 are written **per constraint**, with no normalization.
The implementation that trained the released checkpoint accumulates them **per
group**: the ranking term divided by the squared group size, the selectivity
and opposite-issue terms by the group size, summed across the batch's groups.

This package reproduces the **source arithmetic**, because that is what the
released weights were trained with and what every published number reflects.
The printed form is available on every term:

```python
ranking_loss(scores, ranks, normalize=False)        # Equation 4 as printed
full_objective(..., normalize_auxiliary=False)       # all three terms
```

A test asserts both forms and the exact factor relating them, and that only the
normalized form reproduces the frozen total.

**Why normalize at all.** Group size varies with how many recipes found a clip
eligible — a property of the *audio*, not of what should be learned from it.
Without normalization, a comparison group of eight would contribute roughly
twice the selectivity pressure of a group of four, so clips that happened to
admit more recipes would dominate the auxiliary terms.

## Training configuration

Recovered from the canonical arm's own recorded command line, not from memory.

| | |
|---|---|
| arm | `b2_joint_stage3_text2` (adapted) |
| optimizer | AdamW, weight decay 1e-2 |
| learning rate | 3e-4 fusion, 3e-5 adapted encoders |
| epochs | 60 |
| seed | 42 |
| fusion hidden | 2048 → the paper's 2560 / 2048 / 1024 / 512 |
| unfrozen | 2 RoBERTa layers, 1 HTSAT stage, plus both projections |
| groups per batch | 12 → Figure 1's 4 severity + 8 comparison |
| state identity | `(recipe, severity)` |
| SigLIP init | scale `log 10`, bias −10 |

The strongly negative bias initialization is not arbitrary: most pairs in a
batch are negative, so the loss should start out predicting that.

## What is not here

This is a reference implementation of the objective, not a training harness.
There is no data loader, no optimizer schedule, no checkpointing, and no
distributed setup. `full_objective` computes one batch's loss from embeddings
you supply; wiring it to a corpus is yours.

Also absent, deliberately: the post-paper arms. No LoRA, no context ablations,
no external encoders, no auxiliary classification or severity-regression heads,
and no Rank-N-Contrast alternative to `L_rank`. All exist in the research
implementation; none is part of the submitted objective, and including them
would invite comparing them against Table 1 as though they were.

## Try it

```bash
python examples/inspect_batch.py --matrix      # the targets the losses consume
python examples/score_issues.py                # the forward pass
```

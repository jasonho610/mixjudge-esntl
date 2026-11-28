# Issue evidence and menu selection

Paper, Section 4.3. This is what the critic is *for*.

## Issue evidence

For a state `A` and the clean-state description `q₀`, the evidence for issue
`i` is

```
e_i(A) = s(A, q_i) − s(A, q₀)
```

```python
from mixjudge.inference import evidence
from mixjudge.model.mixjudge import MixJudge

model = MixJudge.from_checkpoint(mixjudge_ckpt, clap_ckpt)
similarities = model.score_issues(vocal, backing)          # s(A, q_i)
clean = float(model.embed_text([issues.clean_anchor()])[0]
              @ model.embed_state(vocal, backing))          # s(A, q₀)

e = evidence.evidence_for(similarities, clean)
e.per_issue        # all 11
e.mean             # mean evidence
e.max              # maximum evidence
e.strongest_issue
```

### What the subtraction is for

A raw similarity `s(A, q_i)` carries whatever the clip's own baseline happens
to be — its instrumentation, its recording, its singer. Subtracting the
clean-state similarity removes that baseline, and **that** is what makes two
versions of one clip comparable.

Which is also exactly what bounds the claim:

- **Not a probability.** Nothing bounds it to [0, 1] and nothing calibrates it.
  0.4 does not mean "40% muddy". A test asserts it can exceed 1 and go
  negative, so a future change that clamps it would be caught.
- **Not a cross-song quality meter.** Two songs have two baselines and nothing
  aligns them. Comparing one song's evidence against another's compares
  nothing.
- **Lower is better**, so both policies minimize.

### The two policies

| paper | this package | research implementation |
|---|---|---|
| mean evidence | `policies["mean"]` | `mean_margin` |
| maximum evidence | `policies["max"]` | `margin` |

The research implementation computes two further aggregates, `mean` and
`maxfault`, which are the same summaries **without** the clean-relative
subtraction. They are not the paper's policies. This matters concretely:
`recovery_median_mean` = .741 is *not* the paper's `R_med` of .665.
`aggregate_without_clean_reference` and `all_aggregates` exist only so a reader
who meets those numbers elsewhere can reproduce and recognize them.

The word `problemness` appears in the research implementation and nowhere in
the paper. It is not used here.

## Menu selection

```python
from mixjudge.inference import menu_selection as menu

candidates = menu.build_menu(raw_vocal)                 # 31 renders
aggregates = menu.aggregate_menu(evidence_per_candidate, policy="mean")
selection = menu.select(aggregates)                      # the pick
menu.grade(selection, candidates, professional_vocal)    # only now
```

### The 31 candidates

One fixed menu, identical for every clip and every system — which is what
makes comparisons across systems mean anything.

| | count | |
|---|---|---|
| no edit | 1 | every control at zero |
| single-control | 18 | gain, low shelf (250 Hz), mid bell (at the vocal's own peak), compression, reverb |
| two-control | 12 | three control pairs × two settings each |

The grids are **signed**: a candidate can push a control the wrong way. That is
deliberate, and it is what makes this a genuine choice rather than a severity
dial.

The mid bell is centred on the vocal's own loudest 1/3-octave band between
700 Hz and 5 kHz, so the control acts where the source has energy instead of at
a fixed guess.

### The professional version is hidden until after the pick

This is the experiment, so the API enforces it rather than relying on
discipline:

- `select` takes **aggregates and nothing else** — no audio, no reference, no
  distances.
- A fresh `Selection` has `distances == {}` and `oracle is None`.
- Distances only exist after `grade`, which runs afterwards.

`tests/unit/test_inference.py::test_selection_cannot_see_the_professional_version`
asserts this on the function signatures, so a future parameter cannot quietly
open a channel to the reference.

### Grading

`D` is the absolute RMS-level difference plus the mean absolute log-energy
difference across eight octave bands from 62 Hz to 16 kHz.

```
recovery = (D_no_edit − D_pick) / (D_no_edit − D_oracle)
```

0 is no improvement, 1 reaches the menu's oracle, below 0 moves away from the
professional version.

**Report the median.** The mean is destroyed by clips whose menu barely
improves on no edit: when the denominator is small, a merely-bad pick can score
−27, not because it is 27 times worse but because there was almost no
improvement available to be a fraction of. `summarize` reports
`recovery_median` as the headline, a winsorized mean as a shape check, and the
raw mean only because published files carry the key.

### Chance is not zero

| metric | chance |
|---|---|
| closer rate `C` | **.380**, not .500 |
| whole-menu correlation `ρ_menu` | .000 |
| median recovery `R_med` | **−.291** |
| oracle rank | 16 of 31 |

A uniform random pick is *worse* than no edit, because most of the menu makes
things worse. Reading any of these against zero overstates it.

## What this demonstrates

That issue evidence trained on **synthetic** degradations stays informative for
ordering **real** processing outcomes relative to a held-out professional
version. That is a transfer result, and it is the paper's point.

What it does not demonstrate:

- **Not optimality.** The professional version is "one realization rather than
  a uniquely best mix". Approaching it is evidence of transfer, not of being
  right.
- **Not continuous optimization.** The menu is fixed, bounded, discrete, and
  the selection is one-shot. Separate continuous channel-strip experiments
  exist in the research archive and are deliberately absent here; reading menu
  selection as a differentiable mixing system would misstate the paper.
- **Not interactive readiness.** One ranking of one fixed menu.

## A caution about the fixtures

The examples run on synthetic fixtures — harmonic stacks and band noise — which
are far out of distribution from real vocal recordings. The trained model does
*badly* on them: evidence is dominated by `too_loud` and `harsh` whatever was
injected, and in the selection example the true-closest candidate ranks 30th of
31.

That is what an out-of-distribution input looks like, and it is why the goldens
built from those fixtures pin the **code path** rather than any quality claim.
For what the model's judgment is actually worth, see the paper's Table 1, which
is measured on 88 real raw/professional vocal pairs from MedleyDB.

## Try it

```bash
python examples/score_issues.py --recipe muddy_tone --severity severe
python examples/select_candidate.py --policy max --show-menu

# and on your own audio, where it means something
python examples/select_candidate.py \
    --vocal raw.wav --backing band.wav --professional pro.wav
```

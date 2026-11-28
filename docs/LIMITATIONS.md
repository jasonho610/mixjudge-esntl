# Limitations

What the paper establishes, and — more usefully — what it does not. Read this
before quoting any number from it.

## The claim, stated narrowly

MixJudge makes **explicit, issue-specific judgments** about a vocal mix state,
within a curriculum of 11 issues, and those judgments **transfer** to ordering
a bounded menu of processing alternatives relative to a held-out professional
version.

That is the whole claim. Everything below is outside it.

## What it does not establish

**Not an absolute mix-quality meter.** Issue evidence is clean-relative and
per clip. Two songs have two baselines and nothing aligns them, so evidence
does not compare across songs and is not a quality score.

**Not a uniquely correct mix.** The grading target is a *held-out professional
version* — "one realization rather than a uniquely best mix". Engineers working
from the same material produce substantially different results, which is part
of why the problem is hard. Approaching one realization tests transfer beyond
synthetic states; it does not establish that realization was right.

**Not unrestricted language generalization.** Captions come from a fixed
template grammar over a fixed lexicon. In the fusion-only arm the text tower is
frozen entirely, so the model can only chase wherever CLAP already places a
sentence. The research implementation records a concrete failure here: a
paraphrase far from the training caption distribution collapsed recall for
*both* checkpoints tested.

**Not interactive readiness.** Menu selection is one ranking of one fixed,
31-candidate menu. There is no dialogue, no iteration, and no proposal
mechanism.

**Not a verdict on the compared models.** The paper is explicit: its results
"do not establish that the tested large audio-language models lack mixing
knowledge; rather, their scores under this interface do not reliably solve the
individual critic tasks." Note also that the compared systems receive only the
blend, while MixJudge receives the vocal, the backing, and the blend.

## Scope limits built into the curriculum

**Mono only.** Stereo-width issues are excluded by design: states are mono to
limit construction and modeling complexity, and CLAP mono-averages its input
anyway, so stereo placement is invisible to the model.

**No phase problems.** Omitted for a different reason — the available public
stems do not preserve the multi-microphone relationships that constructing a
realistic phase problem would require.

**Eleven issues are a teaching vocabulary, not a taxonomy of mixing quality.**
A mix can be bad in ways this curriculum cannot name.

**`clean` means no injected problem**, not a universally optimal mix.

**Acceptance rules are implementation-level filtering, not perceptual
validation.** A recipe accepting a state means the edit landed measurably and
safely — not that a listener confirmed the issue is audible. The severity
constants themselves *were* set by an expert-listening calibration pass, but
the per-state gates are acoustic.

## Read every metric against chance

Most of these floor far above zero. Comparing against zero overstates
performance, sometimes dramatically.

| metric | chance |
|---|---|
| issue retrieval R@1 / MRR | .064 / .214 |
| both-poles accuracy `A_opp` | .250 |
| severity correlation `ρ_sev` | .000 |
| full-order accuracy `A_chain` | .048 |
| selectivity `S_sel` | .091 |
| closer rate `C` | **.380**, not .500 |
| whole-menu correlation `ρ_menu` | .000 |
| median recovery `R_med` | **−.291** |

`R_med`'s negative floor is the one most worth internalizing: a uniform random
pick from the menu is *worse* than doing nothing, because most of the menu
makes things worse.

## Known weaknesses in the reported numbers

**The loss weights are not test-independent.** The research repository
discloses this about its own 0.3/0.1/0.1: they were grid-selected on a
since-retired corpus, and every later decision to retain them was made while
viewing frozen test-corpus results. The paper reports them as set
heuristically. `mixjudge.losses.objective.WEIGHTS` carries the disclosure in
its own comment.

**Per-issue retrieval is very uneven.** From the adapted arm's own per-issue
R@1: `under_compressed` .705 and `too_loud` .267 against `dull` .000 and
`too_dry` .000. The headline T→A of .164 is an average over issues the model
handles well and issues it does not handle at all.

**Brightness is the weakest axis** for opposite-issue discrimination: .566
against .836–.989 for the other four. `harsh` and `dull` are the pair the model
most often confuses about direction.

## Limits of this repository specifically

**The reference implementation is not a training harness.** No data loader, no
optimizer schedule, no checkpointing. `full_objective` computes one batch's
loss from embeddings you supply.

**The test fixtures are synthetic and out of distribution.** They verify code
paths, not model quality. The trained model does badly on them. See
[`INFERENCE.md`](INFERENCE.md).

**Bit-exactness is demonstrated at one pinned dependency set.** The recipes
reproduce the research implementation's audio exactly under numpy 2.4.6 /
scipy 1.17.1 / pedalboard 0.9.23. Whether a newer pedalboard renders
identically is unknown, and the suite does not claim it — the hash test skips
and says so, falling back to acoustic measurements.

**GPU agreement is untested.** The extraction machine has no CUDA device, so
`test_gpu_inference_agrees_with_cpu` has never run. CPU inference is verified
against the research implementation to 4.6e-07.

**Three recipes never reject.** `too_wet_quantity`, `too_wet_timing`, and
`too_dry_band_contrast` accept on every path — a property of the submitted
implementation, recorded in
[`../tests/fixtures/contract_manifest.json`](../tests/fixtures/contract_manifest.json)
under `declared_gaps` rather than worked around.

## Licensing

Non-commercial, with ShareAlike, by inheritance. MoisesDB and MedleyDB are
CC BY-NC-SA, MUSDB18-HQ is non-commercial, and the released weights are derived
from all three. The CLAP backbone's own licence is not stated by its
publisher. pedalboard, which the recipes require, is GPL-3.0. See
[`../NOTICE`](../NOTICE).

## The authoritative record

The research repository's `docs/limitations/threats.md` is the standing,
numbered threat register this summarizes. Two items from it are worth
repeating: results span multiple commits, and some were produced from a dirty
working tree.

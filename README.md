# MixJudge

**A language-queryable critic for vocal mixing.**

Mixing is not only a problem of producing a treatment, but of assessing the
result. MixJudge judges whether a vocal mix exhibits an issue you name in
words — *too loud*, *muddy*, *harsh* — and applying that same judgment to
different versions of a mix gives a common basis for comparing processing
alternatives.

| | |
|---|---|
| 📄 **Paper** | [arXiv:2610.30783](https://arxiv.org/abs/2610.30783) — submitted to ICASSP 2027 |
| 🎧 **Listen first** | **[mixjudge.netlify.app/demo](https://mixjudge.netlify.app/demo)** — hear the issues and the menu selections |
| 📊 **Full presentation** | **[mixjudge.netlify.app](https://mixjudge.netlify.app/)** — method, results, and figures |

This repository is a **reference implementation and inference toolkit**: the
curriculum, the objective, the architecture, and the inference path, each with
tests that compare it against the implementation the paper's numbers came from.
It is not a dataset release and not a full training harness.

---

## What it does

```bash
pip install -e .

python examples/generate_caption.py      # the caption grammar, from a seed
python examples/apply_recipe.py          # one degradation, with its gates
python examples/inspect_batch.py         # a same-content training batch
python examples/score_issues.py          # issue evidence for a mix state
python examples/select_candidate.py      # rank a 31-candidate menu
```

Seven things a reader can do here:

1. inspect the vocal-mix curriculum — 11 issues plus clean, 5 opposite pairs;
2. generate captions and apply the 18 degradation recipes;
3. read and execute the submitted loss functions;
4. construct and inspect a same-content training batch;
5. load a released checkpoint and compute issue evidence;
6. rank a menu of processing alternatives; and
7. reproduce frozen reference outputs from the research implementation.

## The curriculum

A **clip** is a 10-second vocal-and-backing excerpt, an **issue** names an
audible problem, a **recipe** is signal processing that instantiates an issue,
and a **state** is one processed version of a clip.

Eleven issue labels plus `clean`. The first ten form five opposite pairs;
`masking` has no named opposite in text vocabulary, so no twelfth symmetric
label is forced.

| axis | pair |
|---|---|
| level | `too_loud` ↔ `too_quiet` |
| body | `muddy` ↔ `thin` |
| brightness | `harsh` ↔ `dull` |
| space | `too_wet` ↔ `too_dry` |
| dynamics | `over_compressed` ↔ `under_compressed` |
| interaction | `masking` (one-sided) |

`clean` means no injected problem — not a universally optimal mix. The issues
are a teaching vocabulary, not an exhaustive account of mixing quality.

Eighteen heuristic recipes realize these eleven issues at mild, medium, and
severe. Each one checks eligibility, applies a severity-scaled degradation,
normalizes loudness for most non-level recipes, and then applies its own
acceptance rules. Some issues use several recipes so that one issue is not
tied to a single signal transformation. States are mono: stereo-width issues
are excluded, and phase is omitted because the public stems do not preserve
the multi-microphone relationships realistic phase problems would need.

See [`docs/CURRICULUM.md`](docs/CURRICULUM.md) and
[`docs/RECIPES.md`](docs/RECIPES.md).

## The model

MixJudge receives the backing `b`, the vocal `v`, their blend `m`, and a text
description `q` naming the issue to judge. CLAP encodes the three audio roles
and the text; learned role embeddings mark each slot, and a relational fusion
network combines the slots with the vocal-minus-backing and
blend-minus-backing differences:

![MixJudge architecture](assets/architecture.svg)

```
z_A = norm F([h̃_b, h̃_v, h̃_m, h̃_v − h̃_b, h̃_m − h̃_b]),  h̃_r = h_r + e_r
s(A, q) = z_Aᵀ z_q
```

Training combines SigLIP state matching with a severity-ranking loss and two
margin losses — issue selectivity and opposite-issue:

```
L = L_sig + .3 L_rank + .1 L_sel + .1 L_opp
```

Every training group holds different states of the *same* clip, so song or
singer identity is not a usable shortcut. A **severity group** holds the clean
state and every available severity of one recipe; a **comparison group** holds
the clean state and up to seven recipes at one nominal severity.

![Same-content batch construction](assets/batch_construction.svg)

See [`docs/MODEL_AND_LOSSES.md`](docs/MODEL_AND_LOSSES.md).

## Issue evidence

For a state `A` and the clean-state description `q₀`, the evidence for issue
`i` is

```
e_i(A) = s(A, q_i) − s(A, q₀)
```

**Mean evidence** summarizes the eleven values; **maximum evidence** takes the
strongest. Each policy selects the candidate with the lowest aggregate.

This is **clean-relative evidence for comparing versions of the same clip**. It
is not a probability, and it is not a cross-song quality meter: nothing
calibrates it across songs, and the subtraction is what makes two versions of
one clip comparable in the first place.

See [`docs/INFERENCE.md`](docs/INFERENCE.md).

## Headline results

From the paper's Table 1, which draws on `artifacts/core_eval/aggregates.json`
in the research repository. Retrieval entries are R@1/MRR; slash-separated menu
entries are mean/max evidence.

| | T→A | A→T | A_opp | ρ_sev | A_chain | S_sel | C | ρ_menu | R_med |
|---|---|---|---|---|---|---|---|---|---|
| Frozen CLAP | .050/.203 | .066/.230 | .266 | .331 | .442 | .172 | .330/.284 | .146/.147 | −.552/−.636 |
| Music Flamingo | .097/.255 | .061/.212 | .250 | .235 | .189 | .119 | .364/.318 | .168/.056 | −.218/−.303 |
| Audio Flamingo Next | .093/.237 | .041/.191 | .243 | .175 | .170 | .129 | .523/.386 | .350/.082 | .134/−.466 |
| Qwen2.5-Omni | .142/.296 | .057/.203 | .374 | .309 | .239 | .197 | .398/.386 | .290/.305 | −.060/−.211 |
| **MixJudge (fusion-only)** | .112/.274 | .097/.254 | .727 | .768 | .713 | .793 | .705/.648 | .609/.638 | .567/.500 |
| **MixJudge (adapted)** | **.164/.321** | **.117/.297** | **.839** | **.971** | **.922** | **.838** | **.727/.716** | **.730/.721** | **.665/.684** |
| Chance | .064/.214 | .064/.214 | .250 | .000 | .048 | .091 | .380/.380 | .000/.000 | −.291/−.291 |

`A_opp` both-poles accuracy, `ρ_sev` severity correlation, `A_chain` full-order
accuracy, `S_sel` selectivity, `C` closer rate, `ρ_menu` whole-menu
correlation, `R_med` median recovery.

**Read these against chance, not against zero.** Most of these metrics floor
well above it: `C` floors near .380 rather than .500, `A_opp` at .250,
`S_sel` at .091, and `R_med` at **−.291**. A value compared against zero
overstates it.

## Checkpoints

Weights are distributed separately from this repository, on Hugging Face:
**[`Jasonho610/mixjudge-checkpoints`](https://huggingface.co/Jasonho610/mixjudge-checkpoints)**.

| arm | file | SHA-256 | size |
|---|---|---|---|
| adapted (paper's main result) | `checkpoints/e644dd4d6ce71d56__b2_joint_stage3_text2_best.pt` | `e644dd4d…af20f68f` | 194.8 MB |
| fusion-only | `checkpoints/d53f2f4d916c0d87__sweep_c4_a6_full_best.pt` | `d53f2f4d…c75e873a` | 31.5 MB |
| CLAP backbone | `checkpoints/fae3e9c087f2909c__music_audioset_epoch_15_esc_90.14.pt` | `fae3e9c0…` | 2.35 GB |

Verify before use — the loader checks the hash and refuses a mismatch:

```bash
python -m mixjudge.model.checkpoint --verify <path-to-checkpoint>
```

The archive also carries a post-paper `b3_lora_joint_r8` checkpoint. It is a
LoRA variant, not a row in the paper's Table 1 — do not compare it against the
table as though it were.

> **Licence.** The archive is published under "other" terms rather than a named
> licence, because the weights were trained on MoisesDB and MUSDB18-HQ and
> evaluated on MedleyDB, all of which are non-commercial with ShareAlike. Treat
> the checkpoints as non-commercial and ShareAlike-encumbered, and read
> [`NOTICE`](NOTICE) before redistributing anything derived from them.

## Datasets

None are redistributed here, and none are required to run the tests.

| corpus | licence | role |
|---|---|---|
| MoisesDB | CC BY-NC-SA 4.0 | training (236 songs) |
| MUSDB18-HQ | non-commercial | training (134 songs) |
| MedleyDB 1.0 / 2.0 | CC BY-NC-SA 4.0 | evaluation (23 selected songs) |

Training synthesis yields 78,740 state-caption examples. Evaluation uses 4,557
synthetic examples and 88 raw/professionally-processed vocal pairs. Classical
songs, songs with multiple vocal stems or fewer than three usable stems, and
songs failing the vocal-audibility floor are excluded; the training set
excludes tracks shared with the MedleyDB evaluation set. All audio is 44.1 kHz.

Every test fixture in this repository is **synthesized from seeded NumPy**, so
the suite runs with no corpus and no network. See
[`tests/fixtures/signals.py`](tests/fixtures/signals.py).

## What this does and does not establish

The paper's claim is scoped to explicit judgment and comparison within this
curriculum and this bounded menu. It does **not** establish:

- an absolute mix-quality meter — issue evidence is clean-relative, per clip;
- that one professional mix is uniquely correct — the grading target is a
  **held-out professional version**, one realization among many, and
  approaching it tests transfer beyond synthetic states rather than optimality;
- unrestricted language generalization — captions come from a fixed lexicon,
  and the text tower is frozen in the fusion-only arm;
- interactive readiness — menu selection is a one-shot ranking of a fixed menu;
- that the compared audio-language models lack mixing knowledge — only that
  their scores under this interface do not reliably solve these tasks.

Two further scoping notes. The compared systems receive only the blend, whereas
MixJudge receives the vocal, the backing, and the blend. And the recipes'
acceptance rules are implementation-level filtering, not perceptual validation.

**Menu selection is not continuous optimization.** This repository implements
the paper's bounded 31-candidate menu study. Separate experiments on continuous
channel-strip optimization are post-paper work and are deliberately not
included here; do not read menu selection as a differentiable mixing system.

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Development

```bash
pip install -e ".[dev]"
./scripts/self_test.sh         # everything, stops at the first failure
pytest -q tests/equivalence    # just the comparisons against the research code
```

The model tests skip unless the weights are present. To run them:

```bash
pip install -e ".[dev,model]"
export MIXJUDGE_CLAP_CKPT=.../fae3e9c087f2909c__music_audioset_epoch_15_esc_90.14.pt
export MIXJUDGE_MODEL_CKPT=.../e644dd4d6ce71d56__b2_joint_stage3_text2_best.pt
pytest -q -m needs_checkpoint
```

The equivalence suite compares this package against outputs frozen from the
research implementation, recorded in
[`tests/fixtures/golden/`](tests/fixtures/golden/) and described by
[`tests/fixtures/contract_manifest.json`](tests/fixtures/contract_manifest.json).
That manifest also lists, explicitly, what remains unverified — see
[`docs/rebuild_reports/`](docs/rebuild_reports/) for the per-phase record.

## Licence

MIT for this repository's code; see [`LICENSE`](LICENSE).

Not covered by it, and documented in [`NOTICE`](NOTICE): the model weights, the
source corpora, and the third-party packages. One is worth repeating here —
**pedalboard is GPL-3.0**, and the recipes cannot run without it. Shipping a
combined artefact that bundles both puts that artefact under GPL-3.0; only
`mixjudge.curriculum.recipes` depends on it.

## Acknowledgements

MixJudge is built on **LAION-CLAP** (Elizalde et al., ICASSP 2023), whose audio
and text encoders provide the joint representation this work judges mixes in,
and on **HTS-AT** (Chen et al., ICASSP 2022), its audio transformer. The
backbone weights are LAION's own publicly released music-and-AudioSet CLAP
checkpoint, `music_audioset_epoch_15_esc_90.14.pt` — every MixJudge arm starts
from it, and the adapted arm fine-tunes only its last HTSAT stage and last two
RoBERTa layers. What is new here sits above that backbone; the representation
it stands on is LAION's. Citations are in [`NOTICE`](NOTICE).

Thanks also to the maintainers of **MoisesDB**, **MUSDB18-HQ**, and
**MedleyDB**, without whose multitrack releases this curriculum could not have
been built, and to **pedalboard**, which renders every degradation in it.

## Citation

```bibtex
@article{ho2026mixjudge,
  title   = {MixJudge: Learning a Language-Queryable Critic for Vocal Mixing},
  author  = {Ho, Kuan-Hsun and Cheng, Yuan-Chiao and Yeh, Yen-Tung
             and Yang, Yi-Hsuan},
  journal = {arXiv preprint arXiv:2610.30783},
  year    = {2026},
  note    = {Submitted to ICASSP 2027},
  url     = {https://arxiv.org/abs/2610.30783}
}
```

MixJudge builds on LAION-CLAP; please cite it too — the entries are in
[`NOTICE`](NOTICE).

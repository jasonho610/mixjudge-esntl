# Phase 6 — MixJudge model and checkpoint loading

**Gate result: PASS.**

Not `PASS WITH TODO`. Phase 0 declared this phase unverifiable because no
checkpoint was reachable; the checkpoint archive became public mid-rebuild, so
the gate was executed properly instead: the public implementation reproduces
the research implementation's scores on the released adapted checkpoint.

## Files added

| path | what it is |
|---|---|
| `mixjudge/model/relational_fusion.py` | role embeddings and Equation 1 |
| `mixjudge/model/checkpoint.py` | loading, verification, inspection, CLI |
| `mixjudge/model/mixjudge.py` | the full model with CLAP encoders |
| `tests/fixtures/golden/model.json` | trained-model scores, from the source |
| `tests/equivalence/test_fusion.py` | 6 tests, no checkpoint needed |
| `tests/equivalence/test_model.py` | 14 tests against the real weights |
| `tests/unit/test_model.py` | 37 architecture and failure-mode tests |

## Sources consulted

`mixstate/models/fusion.py` (`FusionMLP`, `MixJudgeCLAP.fuse_embeddings`),
`mixstate/models/backbone.py` (`CLAPBackbone`), `scripts/eval_mixjudge.py`
(`load_fusion_ckpt`), `scripts/train_structured.py` (the checkpoint save
block), and `scripts/eval4_common.py` (`judge_embed`, `make_blend`,
`embed_panel`, `bell_hz_for`).

## The verification

Three checkpoints were downloaded from
`Jasonho610/mixjudge-checkpoints` and **all three matched the SHA-256 values
recorded in the research repository's archive-verification manifest**, byte for
byte:

| file | sha256 | bytes |
|---|---|---|
| adapted | `e644dd4d…af20f68f` | 194,834,225 |
| fusion-only | `d53f2f4d…c75e873a` | 31,481,493 |
| CLAP backbone | `fae3e9c0…caf6dedd` | 2,352,471,003 |

The comparison is genuinely independent on the audio side. The golden was
generated through the research repository's **vendored** copy of `laion_clap`;
this package depends on the **published** release (1.1.7). Results:

| quantity | agreement |
|---|---|
| anchor panel text embeddings | **bit-identical** (SHA-256 match) |
| clean anchor text embedding | **bit-identical** |
| per-issue similarities | within **4.5e-07** across 10 states × 11 issues |
| clean similarity | within 4.6e-07 |
| state embeddings | last-bits differ; components within 4.6e-07 |

Text reproduces exactly; audio does not, and the reason is specific — the audio
path runs a resampler, a mel transform, and a 72M-parameter Swin encoder in
float32, and two independent copies of the library accumulate in different
orders. `STATE_TOLERANCE` is set to 5e-06, an order of magnitude above the
measured worst case, and the test prints the actual difference when it fails.

**The submitted hyperparameters are confirmed by the weights themselves**,
independently of the config-delta artifact Phase 0 recovered them from: seed
42, 60 epochs, lr 3e-4 / 3e-5 / 3e-5, 2 RoBERTa layers, 1 HTSAT stage,
`fusion_hidden` 2048, `loss siglip`, `lam_ord/sel/comp` 0.3/0.1/0.1,
`dim_balance` true, 12 groups per batch. And the fusion weights are literally
`[2048, 2560]`, `[1024, 2048]`, `[512, 1024]` — the paper's 2560 → 2048 → 1024
→ 512.

The trainable scope matches the paper's description of `adapted` to within a
rounding: 7.87M fusion and roles, 25.99M audio encoder (one HTSAT stage plus
`audio_projection`), 14.83M text encoder (two RoBERTa layers plus
`text_projection`), 6.7k auxiliary.

## Five findings

**`extra_params` is `None` in both released checkpoints.** The trained SigLIP
scale and bias were not persisted — a known gap the research implementation's
own save block documents having fixed only later. This does not affect
inference, which uses cosine similarity and never touches them, but anyone
recomputing the training loss from a released checkpoint gets the
*initialization* values rather than the trained ones. `CheckpointInfo.summary`
says so explicitly rather than printing nothing.

**The checkpoints carry two auxiliary heads nobody reads.** `dim_head` (a
12-way issue classifier) and `severity_head` (a severity regressor) were
trained as auxiliary objectives and are ignored by the submitted inference
path. This package constructs them anyway — about 6k parameters — because that
is what lets the checkpoint load with **zero** unexpected keys, which is what
makes the key-coverage check mean something. `KEY_GROUPS` labels them "never
read at inference".

**`laion-clap` does not declare torchvision or torchaudio.** It imports
`torchvision.ops` at module load and fails outright without it; torchaudio is
needed for the 44.1 → 48 kHz resample at the model boundary, and a SciPy
resampler would feed the encoder different audio. Both are now in the `[model]`
extra with that reasoning recorded in `pyproject.toml`.

**The RoBERTa pooler loads as randomly initialized**, which would make text
embeddings irreproducible if it were in the path. It is not: two separate
processes produce byte-identical text embeddings, verified directly before
relying on it.

**A shared submodule duplicated every parameter.** Holding a
`RelationalFusion` inside `MixJudge` *and* promoting its parameters to flat
attributes registered each weight twice, so nine `_relational.*` keys appeared
as "missing" from every checkpoint. The scores were correct — the Parameters
were shared objects — but the key-coverage check was meaningless. Fixed by
extracting the fusion arithmetic into free functions (`relational_features`,
`fuse_state`) that both the standalone class and the full model call, owning no
parameters of their own.

## Tests executed

```
$ MIXJUDGE_CLAP_CKPT=... MIXJUDGE_MODEL_CKPT=... \
    .venv-model/bin/python -m pytest tests/equivalence/test_model.py
14 passed in 45.57s

$ ... pytest tests/unit/test_model.py
36 passed, 1 skipped in 16.87s

$ .venv/bin/python -m pytest tests/equivalence/test_fusion.py
6 passed in 0.51s
```

Against the plan's ten required tests:

| required | where |
|---|---|
| 1. loads with no missing or unexpected keys | `test_checkpoint_loads_with_no_unexpected_or_missing_weights` — zero unexpected, and every missing key is a frozen encoder weight CLAP supplies |
| 2. config and checkpoint hashes verified | `test_checkpoint_is_the_one_the_golden_used`, `test_checkpoint_args_match_the_golden`, `test_verify_file_*` |
| 3. input shapes and role order asserted | `test_concatenation_order_is_exactly_equation_one` (slice by slice), `test_both_differences_are_against_the_backing`, `test_role_parameter_names_match_the_released_checkpoints`, `test_malformed_slots_are_rejected` |
| 4. embeddings finite with expected norms | `test_embeddings_are_finite_and_unit_norm`, `test_scores_are_bounded_cosines` |
| 5. golden embeddings or scores match the source | `test_issue_similarities_match_the_source`, `test_state_embeddings_match_the_source`, `test_issue_ordering_matches_the_source` |
| 6. CPU inference succeeds | the whole model suite runs on CPU; `test_cpu_inference_is_deterministic` |
| 7. GPU agrees within tolerance | written, **skipped** — no CUDA device on this machine |
| 8. stereo, wrong rate, mismatched length, silence, missing backing | `test_stereo_input_is_mono_averaged`, `test_silence_produces_a_finite_embedding`, `test_mismatched_lengths_are_truncated_to_the_shorter`, `test_empty_and_non_finite_audio_are_rejected`; the wrong-rate case is refused by `examples/score_issues.py` with an actionable message, since the model has no rate argument to misuse |
| 9. frozen parameters unchanged under a gradient step | `test_frozen_parameters_do_not_move_under_one_gradient_step`, `test_frozen_encoder_weights_are_unchanged_by_a_forward_pass` |
| 10. intended trainable parameters get finite gradients | same test, plus `test_fusion_gradients_are_finite` |

## Unresolved items

1. **GPU inference is untested.** No CUDA device here. The test exists and is
   skipped, so it will run on the first machine that has one.
2. **The fusion-only checkpoint is downloaded and hash-verified but not
   score-verified.** Only the adapted arm has a golden. Adding one is a
   `--groups model` re-run with `MIXJUDGE_MODEL_CKPT` pointed at the other
   file; the loader already handles it, since `is_adapted` is read from the
   weights rather than a flag.
3. **Post-paper checkpoint kinds are refused rather than supported.** LoRA,
   external-encoder, and context-arm checkpoints raise an actionable
   `ValueError` naming what they are. That is deliberate: loading one and
   comparing it against Table 1 would be the error worth preventing.

## Deviations from the submitted implementation

**The post-paper architecture is absent.** `MixJudgeCLAP` carries LoRA
support, four context arms with null-slot substitution, external encoders with
a slot adapter, a `TextAdapter`, and five fusion-slot variants. None is part of
the submitted model. `check_consistency` refuses a checkpoint that records any
of them instead of silently loading a different architecture.

**Naming.** `MixJudgeCLAP` → `MixJudge`; `CLAPBackbone` → `CLAPEncoders`;
`fuse_embeddings` → `fuse`; `_text_embed` → `embed_text`. The parameter names
in the state dict are untouched, because they are the checkpoint's interface.

# Phase 0 — Evidence inventory and behavioral contract

**Gate result: PASS WITH TODO.**

The TODO is the checkpoint, which the plan's Phase 0 gate explicitly permits:
"Missing checkpoint redistribution permission may be `PASS WITH TODO`;
uncertain method behavior is `FAIL`." No method behavior is uncertain — every
novel component has an authoritative source and a frozen golden, except the
trained weights themselves, which are not on this machine and are not yet
redistributable.

## Files added

| path | what it is |
|---|---|
| `tests/fixtures/signals.py` | the synthetic fixture generators, 24 signals |
| `tests/fixtures/golden/curriculum.json` | vocabulary, lexicons, captions, anchors, eval templates |
| `tests/fixtures/golden/recipes.json` | 111 recipe cases over all 18 recipes |
| `tests/fixtures/golden/grouping.json` | group construction, state identity, target matrices, ranking pairs |
| `tests/fixtures/golden/losses.json` | every loss term and the combined objective |
| `tests/fixtures/golden/fusion.json` | the fusion forward on fixed weights |
| `tests/fixtures/golden/inference.json` | evidence policies, the 31-candidate menu, the distance metric |
| `tests/fixtures/contract_manifest.json` | the generated behavioral contract |
| `scripts/freeze_goldens.py` | generates the goldens from the source implementation |
| `scripts/build_contract_manifest.py` | generates and `--check`s the contract |
| `scripts/check_contract.py` | the Phase 0 gate |

## Authoritative sources

Located and recorded for all thirteen components the public package will
carry. The contract manifest holds the full mapping; the table below is the
part a reader is most likely to get wrong.

| component | authoritative source |
|---|---|
| 11 issues and clean | `mixstate/dsp/__init__.py::REGISTRY`, `DIMENSIONS` |
| 5 opposite pairs | `mixstate/data/frames.py::DIRECTION_PAIR` |
| 18 recipes and severity settings | each module under `mixstate/dsp/`; constants are inline |
| applicability and acceptance | folded into each recipe's own single call; **not** `mixstate/dsp/proxies.py` or `mixstate/data/applicability.py`, both retired |
| caption grammar and lexicons | `mixstate/data/frames.py` → `mixstate/data/captions.py::caption_for` |
| same-content batch construction | `scripts/train_structured.py::build_groups` |
| state identity and SigLIP targets | `scripts/train_structured.py::state_key_recipe_severity` |
| ranking, selectivity, opposite-issue | `scripts/train_structured.py::main.batch_loss`, lines ~1009–1134 |
| relational fusion | `mixstate/models/fusion.py::FusionMLP`, `MixJudgeCLAP.fuse_embeddings` |
| issue anchors and clean anchor | `scripts/build_frame_captions.py::ANCHORS`, `frames.py::CLEAN_CAPTIONS[0]` |
| issue evidence | `scripts/eval4_common.py::all_criteria` |
| mean and maximum evidence policies | the `mean_margin` and `margin` keys of that same function |
| the submitted adapted checkpoint | `b2_joint_stage3_text2`, sha256 `e644dd4d…f68f`, on the GPU server |

Three findings here are worth stating plainly, because an extraction that
missed them would be wrong in a way no test would catch:

**The losses are not modules.** They are closures inside `main()` in
`scripts/train_structured.py`. There is no importable loss function in the
research repository, so Phase 5 is a genuine extraction rather than a move.

**The source arithmetic is not the printed equations.** The ranking term is
divided by the squared group size and the selectivity and opposite-issue terms
by the group size, then summed across the batch's groups. Equations 2–4 in the
paper carry no normalization. The released checkpoint was trained with the
normalized form, so that is what the public reference implements, with the
unnormalized per-constraint values exposed alongside for readers checking the
paper. Recorded in the manifest as
`components.objective.known_deviation_from_paper_notation`.

**The slot names are inverted relative to intuition.** In the source,
`fuse_embeddings(h_s, h_x, h_m)` takes `(backing, vocal, blend)`: `role_sub`
marks the **backing** and `role_stem` marks the **vocal**. The docstring still
says "submix"/"stem". The public API uses the paper's names throughout.

The submitted configuration was recovered from
`artifacts/core_eval_extensions/issue_level_siglip_v1/audits/config_delta_vs_b2.json`,
which records B2's full command line. `--fusion-hidden 2048` is what produces
the paper's 2560 → 2048 → 1024 → 512 fusion network, and `--groups-per-batch 12`
with `ladder_frac=1/3` is what produces Figure 1's four severity groups and
eight comparison groups. The loss weights carry the research repository's own
disclosure that 0.3/0.1/0.1 are not test-independent; that disclosure is
reproduced in the manifest rather than smoothed over.

## Fixtures

Twenty-four synthetic signals, all generated from seeded NumPy. No sample
originates from MedleyDB, MoisesDB, or MUSDB18-HQ. This is not a convenience
choice: all three are CC BY-NC-SA, ShareAlike constrains redistributing derived
audio, and the demo audio already sitting in the research repository
(`artifacts/mixjudge_netlify_bundle/audio/`) is MedleyDB-derived and therefore
could not have been used.

Because `numpy.random.default_rng` guarantees a stable bit stream, the fixtures
are pinned by SHA-256 of their float32 bytes rather than committed as
waveforms. The repository contains no binary audio at all, which the gate
enforces.

Fixture design was driven by the recipes' own gates rather than by what sounded
plausible. Four needed dedicated signals to reach a branch at all:

- `vocal_mid_body` — `thin_body_deficit` accepts only a 100–300 Hz zone between
  its "already elevated" and "lacks energy" gates, and `vocal_full`'s own
  196 Hz fundamental puts it on the wrong side.
- `vocal_peaky_3k` — the only way to trip `thin_presence_tilt`'s pre-condition.
- `backing_lowmid` — `muddy_clash`'s mute test needs the backing's 200–500 Hz
  level within a few dB of the vocal's, which `backing_full` cannot reach
  without clipping the `too_loud_level` blend.
- `masking_stems` — the same problem for `masking_static`'s 150–5000 Hz mute
  test, solved with a noise-dominated stem set that carries high in-band RMS
  for a given peak.

The fixture levels are load-bearing in one more place: the summed backing peaks
at 0.28 and the vocal at 0.42 specifically so a +6 dB push stays clean while
+10.5 dB clips. That is the boundary `too_loud_level` and
`too_loud_level_clipped` split on, and it is the only way to get an accepting
case for both of an inverted-gate pair.

## Coverage achieved

- 11 issues, 18 recipes, 111 recorded cases.
- Every one of the 18 recipes has at least one accepting case.
- 15 of 18 have at least one rejecting case, with 1–4 distinct reasons each.
- Every loss term fires on a group where its constraint genuinely exists.
- The menu golden independently reproduces the paper's count: 1 no-edit + 18
  single-control + 12 two-control = 31 candidates.

## Tests executed

```
$ MIXJUDGE_SOURCE=/Users/jasonho/Desktop/CLAP python3 scripts/check_contract.py
PASS manifest sources exist -- 52 references resolved
PASS source hashes match -- 25 files unchanged since freeze
PASS no binary audio in fixtures -- all 24 fixtures synthesized by tests/fixtures/signals.py
PASS goldens match manifest -- 6 files
PASS goldens generated from source -- commit 69f78bbf4bef, 25 source files recorded, source tree had 11 uncommitted path(s) at freeze time; source HEAD has since moved to f65f5966430f
PASS fixture generation deterministic -- 24 signals reproduce their recorded hashes twice over
PASS every component pinned or declared -- 12 pinned by a golden, 1 declared unverifiable
PASS every recipe has an accepting case -- 18 recipes; 3 have no rejecting branch in the source, all declared
8/8 checks passed (0 failed, 0 skipped)

$ python3 scripts/build_contract_manifest.py --check
OK: tests/fixtures/contract_manifest.json matches its sources
```

Determinism was checked as the plan requires: fixture generation is invoked
twice in the same process and compared, then compared against the hashes
recorded when the goldens were frozen.

## Unresolved items

1. **No checkpoint is reachable from this machine.** Neither a MixJudge
   checkpoint nor the CLAP backbone (`music_audioset_epoch_15_esc_90.14.pt`)
   is present, and `Jasonho610/mixjudge-checkpoints` is private pending the
   licensing question the research repository records as T9. Consequence: the
   goldens deliberately avoid every path that needs trained weights. The fusion
   architecture is still covered exactly, because `fuse_embeddings` consumes
   precomputed slot embeddings and needs no encoder. What is **not** covered is
   agreement between the public loader and the released weights, and any
   absolute score the paper reports.

2. **`too_dry_dereverb` depends on an undeclared ML model.** The source calls
   `audio_separator.Separator` and downloads `UVR-DeEcho-DeReverb.pth`, declared
   in neither `requirements.txt` nor `pyproject.toml` of the research
   repository. The recipe already accepts the dereverbed signal as an argument
   (`dry_ish`), so the goldens pass one in and the ML dependency is never
   exercised. The public package will make that argument the primary interface
   and the model an optional extra.

3. **`masking_static`'s audibility gate is unreachable end to end.** Attenuating
   the winning stem enough to trip it also drops the mute-test gain below its
   threshold, so the mute test refuses first. Three of the four gates are
   covered end to end; this one will be covered by a unit test of the selection
   function in isolation.

4. **Cross-version DSP stability is not guaranteed.** pedalboard's `Limiter`,
   `PeakFilter`, and `Reverb` and SciPy's filter design are not documented as
   bit-stable across versions, and the freeze ran numpy 2.4.6 against a
   research `pyproject.toml` that pinned `numpy<2.0.0`. Each golden records the
   environment that produced it; sample hashes are checked only when versions
   match, while the accept/reject decision, reason string, and acoustic
   measurements are always checked.

5. **Three recipes have no rejecting branch.** `too_wet_quantity`,
   `too_wet_timing`, and `too_dry_band_contrast` return `ok=True` on every path.
   This is a property of the source, not a fixture gap, so it is documented
   rather than papered over. `too_dry_band_contrast`'s severe severity returns a
   distinctive reason string, which the suite pins as its boundary case.

## Deviations from the plan

**Fixture directories were created before Phase 1.** Phase 0 writes into
`tests/fixtures/`, which the plan's structure introduces in Phase 1. Only the
fixture and golden files exist so far; no packaging, no `mixjudge/` module.

**The Phase 0 gate is a standalone script, not pytest.** Neither available
conda environment has pytest, and the package does not exist yet, so Phase 0
verifies itself through `scripts/check_contract.py`. Phase 1 provisions a venv
with pytest, and the pytest suite from Phase 2 onward consumes these same
goldens.

**The source tree was dirty at freeze time**, and its HEAD has since moved —
another session is working in that repository concurrently. None of the 25
source files the goldens were read from are among the modified paths, and all
25 hashes still match, so the extraction is against committed content. The
freeze commit (`69f78bbf4bef`) is recorded in every golden's provenance block.

## Source environment at freeze

Python 3.13, numpy 2.4.6, scipy 1.17.1, torch 2.12.1, pedalboard 0.9.x, macOS
(Darwin 23.2.0), conda environment `clap`. Recorded in full in each golden's
`provenance.environment`.

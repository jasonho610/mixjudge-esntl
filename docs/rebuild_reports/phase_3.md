# Phase 3 — DSP recipes, applicability, and validation

**Gate result: PASS.**

All 18 recipes match the research implementation **bit-exactly**: SHA-256 over
the rendered float32 agrees on every one of the 117 golden cases, alongside
exact agreement on the accept/reject decision, the reason string, the output
length, and all 13 acoustic measurements per case.

## Files added

| path | what it is |
|---|---|
| `mixjudge/curriculum/measurements.py` | the acoustic primitives the gates read |
| `mixjudge/curriculum/dsp.py` | EQ, compressor, reverb, crossover, ducker |
| `mixjudge/curriculum/recipes.py` | the 18 recipes and `apply_recipe` |
| `mixjudge/curriculum/validation.py` | well-formedness checks and the ladders |
| `examples/apply_recipe.py` | one recipe, its gates, its effect |
| `docs/RECIPES.md` | the roster, the six non-obvious recipes, the policies |
| `tests/equivalence/test_recipes.py` | 9 comparisons over 117 cases |
| `tests/unit/test_recipes.py` | 44 structural and proxy properties |

## Sources consulted

`mixstate/dsp/utils.py`, `mixstate/dsp/eq.py`, `mixstate/dsp/__init__.py`
(`REGISTRY`, `DIMENSIONS`, `apply_recipe`), and all eleven per-issue modules:
`too_loud.py`, `too_quiet.py`, `muddy.py`, `thin.py`, `harsh.py`, `dull.py`,
`too_wet.py`, `too_dry.py`, `over_compressed.py`, `under_compressed.py`,
`masking.py`.

Deliberately **not** consulted: `mixstate/dsp/proxies.py` and
`mixstate/data/applicability.py`. Both are retired in the research
implementation and neither is the live gate — `check_proxy` is imported in
`mixstate/dsp/__init__.py` and never called. `proxies.py` would not even
import, since it references a `mixstate.dsp.space` module that does not exist.
Reading either as part of the pipeline is the trap the research repository's own
code map warns about.

## Bit-exactness

The equivalence suite's strongest check ran rather than skipping:

```
$ .venv/bin/python -m pytest tests/equivalence/test_recipes.py -v
tests/equivalence/test_recipes.py .........                              [100%]
9 passed in 110.62s
```

That includes `test_rendered_audio_is_bit_identical`, which compares SHA-256 of
every rendered vocal and backing against the frozen values. It only runs when
numpy, scipy, and pedalboard match the freeze, which is why the local `.venv`
is pinned to numpy 2.4.6 / scipy 1.17.1 / pedalboard 0.9.23. On a floating
install the test skips with an explicit message and the decision and
measurement checks carry the comparison — which is what CI will exercise.

Getting ~1000 lines of DSP bit-exact on the first run was not luck; it is what
the Phase 0 goldens are for. Any transcription slip in a filter order, an
epsilon, a bisection bound, or an RNG call sequence would have surfaced as a
hash mismatch.

## No separate applicability module

The plan lists `curriculum/applicability.py`. It does not exist here, and that
is a deliberate match to the source rather than an omission: each recipe folds
its own pre-condition and post-condition into one call, and the research
implementation has no live applicability gate at all. Inventing one would be
redesigning behaviour, which the plan's first principle forbids.
`validation.py` therefore holds what is genuinely separable — well-formedness
checks that are independent of whether a state expresses its issue, plus the
severity-ladder audit.

## The dereverb dependency, resolved

Phase 0's second unresolved item is closed. `too_dry_dereverb` now takes
`dry_vocal` as its primary interface, so the recipe is deterministic, testable
offline, and needs no model download. This is not a reimplementation: the
research version already accepts a precomputed dry signal, for exactly this
reason — a caller rendering three severities should run inference once. The
machine-learned path remains available behind the `[dereverb]` extra and raises
an actionable ImportError naming both options if it is missing.

## A real coverage weakness, found and fixed

`vocal_full`'s crest factor is 8.17 dB — **below** `over_compressed`'s severe
ceiling of 10 dB. So the limiter was returning early at every severity and the
recipe applied makeup gain only. The accepting cases were real, but they
exercised none of the compression.

Fixed by adding a `vocal_dynamic` fixture at 25.5 dB crest and re-freezing. The
golden now shows the bisection landing on its target exactly:

| severity | ceiling | measured output crest |
|---|---|---|
| mild | 16 | 16.00 |
| medium | 13 | 13.00 |
| severe | 10 | 10.00 |

The old low-crest cases are retained as a separate `low_crest` case, because
the early-return path is also behaviour worth pinning. Case count went from
111 to 117.

## Tests executed

```
$ .venv/bin/python -m pytest -q tests/
.........................................................................
.............................                                    [100%]
101 passed

$ python3 scripts/check_contract.py           # with MIXJUDGE_SOURCE set
8/8 checks passed (0 failed, 0 skipped)

$ .venv/bin/python examples/apply_recipe.py --smoke
apply_recipe: ok (18 recipes, all reached an accepting branch)
```

Against the plan's nine required tests for this phase:

| required | where |
|---|---|
| 1. an eligible fixture passes, per recipe | `test_every_recipe_has_an_accepting_case` |
| 2. an ineligible or boundary fixture returns the expected reason | `test_every_case_reaches_the_same_decision` (exact reason strings), `test_rejecting_coverage_matches_the_declared_gaps` |
| 3. severity parameters ordered as implemented | `test_every_severity_ladder_is_strictly_ordered` (18/18 strictly monotonic) |
| 4. output length and sample rate preserved | `test_output_lengths_are_preserved`, `test_length_and_sample_rate_are_preserved` |
| 5. NaN, Inf, unsafe output rejected | `test_non_finite_output_is_refused_even_if_the_recipe_accepted`, `test_empty_audio_is_rejected_with_a_clear_error`, `test_state_problems_detects_a_silent_state` |
| 6. the implemented loudness policy | `test_loudness_trimming_recipes_hold_the_vocals_loudness`, `test_level_recipes_deliberately_change_loudness`, `test_the_no_trim_list_is_exactly_the_documented_exceptions`, `test_only_too_dry_band_contrast_edits_the_backing` |
| 7. unexpected clipping rejected | `test_unexpected_clipping_is_rejected` |
| 8. the deliberate clipping recipe keeps its own rule | `test_the_deliberate_clipping_recipe_has_its_own_rule`, `test_destroyed_clipping_is_refused` |
| 9. the intended proxy moves as expected | `test_intended_proxy_moves_in_the_expected_direction` (14 recipes), plus dedicated probes for `harsh_presence`, `under_compressed_fader`, `masking_static`, `too_wet_timing`, and `too_loud_level_clipped`; `test_every_recipe_has_a_proxy_check` asserts no recipe escapes one |

## What the proxy tests cost, and what they found

Six of the fourteen proxy probes failed on their first run, and five were my
probes rather than the recipes:

- `reverb_tail_ratio_db` measures the last 30% of a signal, which describes a
  clip's *structure*, not its reverberance — it moved by 0.07 dB across the
  entire `too_wet_quantity` ladder. What reverb actually does to these fixtures
  is fill the gaps between phrases, so the probe became gap energy relative to
  overall level. That moves cleanly and in the right direction for all four
  reverberation recipes.
- `masking_static` was probed over 150-5000 Hz, far wider than the
  1/3-octave band it actually boosts. Narrowed to the band around the vocal's
  measured presence peak, the backing moves +4.3 dB and the vocal's
  complementary dip is visible too.
- `under_compressed_fader` was probed by frame-level level spread, which
  *decreased*. Frames straddling a phrase boundary dominate that statistic and
  the loudness trim renormalizes the clip. The probe now measures the standard
  deviation of the applied gain in dB, which isolates exactly the wobble the
  recipe introduces, since a constant trim contributes no variance.
- `too_loud_level` was probed at severe, where it correctly *rejects* for
  clipping. Severity is now chosen per recipe.

The sixth was the `over_compressed` crest finding above — a genuine gap in the
fixtures, not in the probe.

## Unresolved items

1. **Cross-version DSP stability is still unproven.** Bit-exactness is
   demonstrated at one pinned version set. Whether pedalboard 0.9.26 renders
   identically is unknown and the suite does not claim it: the hash test skips
   and says why. Carried forward to Phase 8's clean-environment audit.
2. **`masking_static`'s audibility gate is still unreached end to end**, as
   Phase 0 declared. `select_competing_stem` is now a public function, so that
   gate is reachable by a direct unit test; writing it is deferred to Phase 8
   rather than left implicit.

## Deviations from the submitted implementation

**Naming only.** `fig`/`bed` became `vocal`/`backing` in signatures, and
several helpers were renamed for a public API (`lufs_trim` → `loudness_trim`,
`find_prominent_band` → `prominent_band`, `vocal_band_contribution_db` →
`vocal_contribution_db`, `_get_winner_stem` → `select_competing_stem`). Every
constant, epsilon, filter order, bisection bound, reverb table entry, and RNG
call sequence is reproduced exactly — which the bit-identical hash test is the
proof of.

**Omitted as dead code:** `stereo_correlation`, `stereo_width_measure`, and
`spectral_overlap`. No recipe calls them, the curriculum is mono by design, and
shipping a stereo primitive would imply a capability the model does not have.
`band_energy_ratio_db` is retained despite no recipe calling it, because it is
a documented core primitive and the distinction from `band_energy_db` is easy
to get wrong.

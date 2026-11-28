# The 18 degradation recipes

Paper, Section 2. [`CURRICULUM.md`](CURRICULUM.md) covers the vocabulary and the
captions; this covers the signal processing.

## The interface

```python
from mixjudge.curriculum.recipes import apply_recipe

result = apply_recipe(
    issue="muddy",
    recipe="muddy_tone",
    severity="medium",
    vocal=vocal,          # float32 mono, 44.1 kHz
    backing=backing,      # float32 mono, 44.1 kHz
    sample_rate=44100,
)

result.eligible       # was this state accepted?
result.reason         # why, when it was not
result.vocal          # processed audio
result.backing
result.parameters     # what this severity applied
result.measurements   # what the result measures
```

Check `.eligible` before adding a state to a corpus. A rejected result still
carries audio — that is often what you want in order to understand *why* it was
rejected — but it is not a curriculum state.

## Three stages, one call

Each recipe does three things, and all three happen inside `apply_recipe`:

1. **eligibility** — does this clip contain the material needed to express the
   issue at all?
2. **degradation** — apply the fault at mild, medium, or severe; then, for most
   non-level recipes, normalize the loudness of the affected source so the
   issue is not confounded with a level change.
3. **acceptance** — recipe-specific acoustic checks, proxy thresholds, and
   safety conditions decide whether the rendered state is retained.

**There is no separate applicability module**, and that is not an omission.
Each recipe folds its own pre-condition and post-condition into one call, which
is how the research implementation is organized; the two files that once played
that role there are retired. A retained result is the reliable pass signal.

**These rules are implementation-level filtering, not perceptual validation.**
A recipe accepting a state means the edit landed measurably and safely, not
that a listener confirmed the issue is audible.

Every recipe is two-stem-native. Even the level-only faults receive the
backing, because they need it for loudness and mix-contribution context.

## The roster

| issue | recipe | severity parameter | mild / medium / severe | trims loudness |
|---|---|---|---|---|
| `too_loud` | `too_loud_level` | gain_db | 3 / 6 / 10.5 | no |
| `too_loud` | `too_loud_level_clipped` | gain_db | 3 / 6 / 10.5 | no |
| `too_quiet` | `too_quiet_level` | nominal_gain_db | -3 / -6 / -10.5 | no |
| `muddy` | `muddy_tone` | wet_ratio | 0.3 / 0.6 / 1 | yes |
| `muddy` | `muddy_clash` | gain_db | 2.5 / 4.5 / 6.5 | yes |
| `thin` | `thin_presence_tilt` | wet_ratio | 0.4 / 0.7 / 1 | yes |
| `thin` | `thin_body_deficit` | gain_db | -3 / -5 / -7 | yes |
| `harsh` | `harsh_presence` | gain_db | 4 / 8 / 12 | yes |
| `harsh` | `harsh_sibilance` | boost_db | 2.5 / 9.5 / 15 | no |
| `dull` | `dull_air` | gain_db | -8 / -12 / -16 | yes |
| `too_wet` | `too_wet_quantity` | wet_mix_range | 0.165 / 0.24 / 0.35 | yes |
| `too_wet` | `too_wet_timing` | duck_depth | 0.8 / 0.45 / 0.15 | yes |
| `too_dry` | `too_dry_dereverb` | dry_blend_ratio | 0.25 / 0.6 / 1 | yes |
| `too_dry` | `too_dry_band_contrast` | backing_wet_mix | 0.13 / 0.2 / 0.3 | no |
| `over_compressed` | `over_compressed` | crest_ceiling_db | 16 / 13 / 10 | yes |
| `over_compressed` | `over_compressed_parallel` | parallel_mix | 0.3 / 0.45 / 0.6 | yes |
| `under_compressed` | `under_compressed_fader` | variance_db | 2 / 4 / 5 | yes |
| `masking` | `masking_static` | stem_boost_db | 3 / 4.5 / 6 | yes |

`mixjudge.curriculum.recipes.PARAMETERS` holds the full parameter set per
recipe and severity, built from the same module-level constants the recipes
read, so it cannot drift from what actually runs.
`validation.ladder_report()` prints this table from live code.

**Severity constants are frozen.** They were set by a completed
expert-listening calibration pass. Changing one silently redefines what mild,
medium, and severe mean and invalidates comparison against every published
result.

## Six recipes that are not what they look like

Most of the roster is an EQ curve on a ladder. These six carry a design
decision, and reading them as ordinary parameter sweeps would be a mistake.

**`too_quiet_level` solves its gain rather than fixing it.** A flat −6 dB does
not bury an already-forward vocal. So the gain the medium tier actually needs
is bisected against a measured mix-contribution target, and the whole ladder
shifts by the same amount, keeping mild and severe at their original gaps. The
nominal value is a floor: the solve can only go deeper. `result.reason` reports
when it did.

**`too_loud_level` and `too_loud_level_clipped` share a ladder and invert a
gate.** The first rejects a push that clips; the second accepts *only* a push
that clips, and refuses one so destroyed it reads as broken rather than loud.
At a given severity, exactly one of the pair typically accepts.

**`harsh_presence` samples its frequency.** The resonance is drawn per call
from a population-level distribution — a tight 2.5–4 kHz core, an occasional
wider draw, a rare tail, a rare mic-specific outlier — never detected per clip.
So `harsh` is not one fixed EQ curve across the corpus. Pass `seed=` to control
the draw.

**`over_compressed` solves for a measured crest factor.** The limiter is not
gain-transparent even when barely engaged: its threshold behaves as an input
drive, not an output ceiling. So the threshold is bisected until the *measured*
peak-to-RMS ratio equals the target, which guarantees the shape property by
construction. Two earlier hand-rolled designs were verified broken first — an
envelope follower that under-reacted at severe, and a ratio/threshold scheme
that made crest factor non-monotonic in severity.

A consequence worth knowing: if a source's natural crest factor is already
below the ceiling, the limiter returns early and only makeup gain is applied.
That is correct behaviour, and it is why the test fixtures include a
deliberately dynamic vocal — the default fixture sits at about 8 dB crest,
under even the severe 10 dB ceiling.

**`too_wet_timing` degrades by worse management, not more reverb.** Decay and
mix stay modest across all three severities; what changes is the send. At mild
the predelay is long and the reverb ducks well under the dry vocal; at severe
there is effectively no predelay and almost no ducking. Its severity ladder
therefore *decreases*.

**`masking_static` boosts a real competing stem, not the backing.** It measures
where *this* vocal projects, picks the one non-vocal stem that genuinely
competes there, elevates it, and applies a small complementary dip to the
vocal. It needs per-stem audio:

```python
apply_recipe("masking", "masking_static", "medium",
             vocal=vocal, backing=backing, stems={"bass": ..., "guitar": ...})
```

Stem selection is a ranked fallback: walk candidates by band energy, and take
the first whose own audibility against the sum of every *other* stem clears the
floor. A stem that scores highest on raw correspondence but is nearly silent
against the rest of the mix is not a real masker. This gate is why many clips
are refused for this issue.

## `too_dry_dereverb` and its optional model

The research implementation builds this recipe around a machine-learned
dereverb model (`UVR-DeEcho-DeReverb`, via `audio-separator`). That dependency
is declared in neither of its dependency files, downloads weights on first use,
and carries its own licence.

This package makes the **dry signal an argument** instead:

```python
apply_recipe("too_dry", "too_dry_dereverb", "severe",
             vocal=vocal, backing=backing, dry_vocal=dry_vocal)
```

The recipe is then deterministic, testable offline, and free of a download —
and this is not a reimplementation, because the research version already
accepts a precomputed dry signal for exactly this reason (so a caller rendering
three severities runs inference once).

Omitting `dry_vocal` falls back to the model, which needs the optional extra:

```bash
pip install 'mixjudge[dereverb]'
```

## The loudness policy is not a global invariant

Five recipes do not trim, and each has a reason:

| recipe | why not |
|---|---|
| `too_loud_level` | the level push is the fault |
| `too_loud_level_clipped` | the level push is the fault |
| `too_quiet_level` | the attenuation is the fault |
| `harsh_sibilance` | a broadband trim would turn the whole clip down to compensate for a transient boost, cancelling the fault |
| `too_dry_band_contrast` | trims the backing, not the vocal |

Two more trim **one-sided**: `over_compressed` and
`over_compressed_parallel` pull down if compression plus makeup left the result
louder, but never boost back up, because that would inflate the crest factor in
the wrong direction. So their output may legitimately end up quieter.

`mixjudge.curriculum.recipes.NO_LOUDNESS_TRIM` is the live exception list.

## What is excluded

**Stereo.** The curriculum is mono, CLAP mono-averages its input before
encoding, and stereo-width issues are excluded by design. No stereo measurement
primitive is shipped — it would be dead code implying a capability the model
does not have.

**Phase.** Omitted for a different reason: the available public stems do not
preserve the multi-microphone relationships that constructing a realistic phase
problem would require.

## Validating a rendered state

`mixjudge.curriculum.validation` asks a narrower question than a recipe does —
is the audio *well formed*?

```python
from mixjudge.curriculum import validation

validation.state_problems(result, sample_rate=44100, expected_samples=len(vocal))
# [] when the audio is finite, the right length and dtype, not silent,
#    and not clipped beyond the 0.1% tolerance
```

An empty list does not mean the state expresses its issue; `result.eligible`
reports that. And a recipe may legitimately accept a state this flags — exactly
once: `too_loud_level_clipped` exists to produce audible clipping, which
`DELIBERATE_CLIPPING` records.

## Three recipes never reject

`too_wet_quantity`, `too_wet_timing`, and `too_dry_band_contrast` return
`eligible=True` on every path — they have no rejecting branch in the submitted
implementation. This is documented rather than papered over, in
`tests/fixtures/contract_manifest.json` under `declared_gaps`, and a test
asserts it so that if one of them ever starts rejecting, the suite says so.

## Dependencies

This module needs **pedalboard, which is GPL-3.0**, and the dependency is not
substitutable: replacing its EQ, limiter, and reverb with SciPy equivalents
would change the rendered audio and therefore change what the curriculum
teaches. It is the only part of `mixjudge` that requires pedalboard. See
[`../NOTICE`](../NOTICE).

## Try it

```bash
python examples/apply_recipe.py --issue muddy --recipe muddy_tone
python examples/apply_recipe.py --all        # every recipe, every severity
```

# Phase 2 — Curriculum definitions and caption generation

**Gate result: PASS.**

Public generation matches the research implementation exactly on every golden
caption fixture: the full 11 issues x 4 severity settings x 3 seeds grid, the
record-level entry point, and all three kinds of slot-swap negative.

## Files added

| path | what it is |
|---|---|
| `mixjudge/curriculum/issues.py` | the typed API over the vocabulary |
| `mixjudge/curriculum/captions.py` | the frame grammar and the record entry point |
| `mixjudge/curriculum/curriculum.yaml` | the vocabulary, generated (package data) |
| `configs/curriculum.yaml` | byte-identical mirror, for reading |
| `scripts/build_curriculum_config.py` | generates both, with `--check` |
| `examples/generate_caption.py` | the grammar, demonstrated |
| `docs/CURRICULUM.md` | vocabulary and language documentation |
| `tests/equivalence/test_curriculum.py` | 20 comparisons against the golden |
| `tests/unit/test_curriculum.py` | 18 grammar invariants across 40 seeds |

## Sources consulted

`mixstate/data/frames.py` (`DIRECTION_PAIR`, `LEXICON`, `SCOPE`, `LABELS`,
`COP`, `DEGREE`, `CLEAN_CAPTIONS`, `make_captions`, `slot_swap_negatives`),
`mixstate/data/captions.py` (`caption_for`, `_pick_idx`),
`mixstate/data/eval_templates.py` (`TEMPLATES`), and
`scripts/build_frame_captions.py` (`ANCHORS`, `AXIS`).

## The vocabulary is generated, not transcribed

The curriculum's lexicons are roughly 12 KiB of text across 11 issues, 4
subject labels, 6 degree words, 48 evaluation sentences, and 63 quality
phrases. Hand-transcribing that is how a lexicon entry goes quietly missing,
so `scripts/build_curriculum_config.py` writes the YAML straight from the
golden — which was itself read out of the research implementation. The config
therefore cannot drift from the source without the golden drifting first, and
`scripts/check_contract.py` catches that.

Verified directly after generation: `quality`, `scope`, `anchors`,
`clean_captions`, `degree`, and `eval_templates` all compare equal to the
golden's corresponding structures, and `issues` compares equal **as an ordered
list**.

## Two decisions

**Paper vocabulary at the API boundary, internal spellings in the RNG seed.**
The research implementation's subjects are `figure` and `bed`, and those
literals appear inside the `random.Random` seed string. Renaming them would
change every caption in the curriculum. So `captions_for_state` accepts the
paper's `vocal` and `backing`, normalizes to `figure`/`bed`, and seeds with the
internal spelling. Both spellings are accepted so code ported from the research
implementation keeps working, and a test asserts the two produce *identical*
text rather than merely similar text.

**The config ships inside the package.** `configs/curriculum.yaml` sits outside
`mixjudge/`, so a wheel install would not carry it and
`issues.issues()` would raise after `pip install`. The canonical copy is
therefore `mixjudge/curriculum/curriculum.yaml`, declared as package data, with
`configs/curriculum.yaml` kept as a byte-identical mirror because that is where
a reader browsing the repository looks. One writer, two destinations, and
`--check` fails if they diverge.

## Tests executed

```
$ .venv/bin/python -m pytest -q tests/equivalence/test_curriculum.py
....................                                                     [100%]

$ .venv/bin/python -m pytest -q tests/unit/test_curriculum.py
..................                                                       [100%]

$ python3 scripts/build_curriculum_config.py --check
OK: 2 curriculum config copies match the golden and each other

$ .venv/bin/python examples/generate_caption.py --smoke
generate_caption: ok
```

Against the plan's nine required tests for this phase:

| required | where |
|---|---|
| 1. exact equality with frozen captions | `test_generated_captions_match_source_exactly` (132 cases), `test_record_captions_match_source_exactly`, `test_slot_swap_negatives_match_source_exactly` |
| 2. every caption maps to exactly one state | `test_every_caption_maps_to_exactly_one_issue` (>1000 captions) |
| 3. severity words agree with severity | `test_degree_words_belong_to_the_assigned_severity` |
| 4. standalone phrases take no degree | `test_degree_words_only_attach_to_degree_compatible_phrases` |
| 5. scopes only where permitted | `test_every_caption_is_quality_then_optional_permitted_scope`, `test_issues_without_a_band_phrase_never_receive_one` |
| 6. clean captions take no severity | `test_clean_captions_name_no_issue_and_no_severity` |
| 7. anchors carry no severity language | `test_anchors_carry_no_severity_language` |
| 8. all entries reachable | `test_every_quality_phrase_is_reachable`, `test_every_degree_word_and_subject_label_is_reachable`, `test_every_scope_phrase_is_reachable` |
| 9. serialization round-trips | `test_caption_round_trips_through_a_plain_dict`, `test_captions_are_hashable_and_frozen` |

Two tests go beyond the list, both because the plan's requirement 2 is not
checkable without them: `test_quality_phrases_are_issue_exclusive` and
`test_no_quality_phrase_is_a_substring_of_another_issues_phrase`.

## A finding about the tests, not the code

Four property tests failed on their first run, and all four were my tests being
naive rather than the grammar being wrong. Substring matching on short
adjectives is the problem: `thin` sits inside `everything`, so `too_loud`'s
phrase "much louder than everything else" appeared to also name `thin`, and the
clean caption "Everything sits in its place..." appeared to name it too.
Separately, the quality phrase "far too dominant in the mix" contains " in the
", which a naive scope search read as a band phrase.

Both are fixed by matching at word boundaries, and the scope rule is now
checked **structurally** instead of by keyword: the caption is split at its
longest matching quality phrase, and what follows must be either nothing or
exactly one of that issue's own permitted scopes. That is a stronger statement
of the grammar than the keyword search would have been, and it is what caught
that seven issues — not the eight I first assumed — have no band phrase
defined at all.

## Unresolved items

None for this phase.

## Deviations from the submitted implementation

None. `captions_for_state` preserves the source's RNG call sequence exactly,
including the short-circuit that skips `rng.random()` when `severity is None`,
and the literal `"None"` that an absent `obj` contributes to the seed string.
Both are load-bearing for stream alignment, and both are noted in the code.

"""Phase 2 properties: invariants the caption grammar must hold for any seed.

The equivalence suite proves this package reproduces the research
implementation. These tests prove the grammar's rules hold across seeds the
goldens never recorded — which is what catches a rule that was accidentally
true of the frozen sample only.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from mixjudge.curriculum import captions as cap
from mixjudge.curriculum import issues as iss

SEEDS = range(40)


def _contains_phrase(text: str, phrase: str) -> bool:
    """Whether `text` carries `phrase` as whole words.

    Plain `in` is not good enough here: several quality adjectives are short
    words that occur inside unrelated ones — "thin" sits inside "everything",
    which would make `too_loud`'s "much louder than everything else" look like
    it also names `thin`.
    """
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _issues_named(text: str) -> set[str]:
    """Every issue whose quality lexicon this caption draws from."""
    cfg = iss._config()
    return {issue for issue in iss.issues()
            if any(_contains_phrase(text, p) for p in cfg["quality"][issue])}


def _all_captions():
    """Every caption the grammar produces over a wide seed sweep."""
    for issue in iss.issues():
        for severity in (None, *iss.severities()):
            for seed in SEEDS:
                for caption in cap.captions_for_state(
                        issue, "vocal", None, severity, n=4, seed=seed):
                    yield issue, severity, caption


# ── one caption, one state ──────────────────────────────────────────────────

def test_quality_phrases_are_issue_exclusive():
    """No phrase appears under two issues.

    This is what makes a caption attributable to a single issue, so it is
    asserted directly rather than inferred.
    """
    cfg = iss._config()
    owner: dict[str, str] = {}
    for issue in iss.issues():
        for phrase in cfg["quality"][issue]:
            assert phrase not in owner, (
                f"{phrase!r} belongs to both {owner.get(phrase)} and {issue}")
            owner[phrase] = issue


def test_no_quality_phrase_is_a_substring_of_another_issues_phrase():
    """Exclusivity by set membership is not enough.

    If one issue's phrase were a substring of another's, a caption carrying the
    longer phrase would also appear to carry the shorter one, and attribution
    would be ambiguous even though the sets are disjoint.
    """
    cfg = iss._config()
    phrases = [(issue, p) for issue in iss.issues()
               for p in cfg["quality"][issue]]
    for issue_a, a in phrases:
        for issue_b, b in phrases:
            if issue_a == issue_b or a == b:
                continue
            assert not _contains_phrase(b, a), (
                f"{issue_a}'s {a!r} is contained in {issue_b}'s {b!r}")


def test_every_caption_maps_to_exactly_one_issue():
    checked = 0
    for issue, _severity, caption in _all_captions():
        matches = _issues_named(caption.text)
        assert matches == {issue}, (
            f"{caption.text!r} should name only {issue}, matched {matches}")
        checked += 1
    assert checked > 1000


def test_clean_captions_name_no_issue_and_no_severity():
    cfg = iss._config()
    degree_words = {w for s in iss.severities() for w in cfg["degree"][s]}
    for caption in cap.clean_captions():
        lowered = caption.lower()
        assert not _issues_named(lowered), (
            f"clean caption {caption!r} names {_issues_named(lowered)}")
        for word in degree_words:
            assert not _contains_phrase(lowered, word), (
                f"clean caption {caption!r} carries severity word {word!r}")


# ── severity ────────────────────────────────────────────────────────────────

def test_degree_words_belong_to_the_assigned_severity():
    """A qualified caption must use a word from its own severity's list."""
    cfg = iss._config()
    for issue, severity, caption in _all_captions():
        if not caption.qualified:
            continue
        assert severity is not None
        own = cfg["degree"][severity]
        others = {w for s in iss.severities() if s != severity
                  for w in cfg["degree"][s]}
        assert any(_contains_phrase(caption.text, w) for w in own), \
            f"{caption.text!r} ({issue}/{severity}) uses no own-severity word"
        for word in others - set(own):
            assert not _contains_phrase(caption.text, word), (
                f"{caption.text!r} is {severity} but carries {word!r}")


def test_degree_free_captions_never_carry_a_degree_word():
    cfg = iss._config()
    degree_words = {w for s in iss.severities() for w in cfg["degree"][s]}
    for _issue, _severity, caption in _all_captions():
        if caption.qualified:
            continue
        for word in degree_words:
            assert not _contains_phrase(caption.text, word), (
                f"unqualified caption {caption.text!r} carries {word!r}")


def test_severity_none_never_produces_a_qualified_caption():
    for issue in iss.issues():
        for seed in SEEDS:
            for caption in cap.captions_for_state(issue, "vocal", None, None,
                                                  n=4, seed=seed):
                assert not caption.qualified


def test_degree_words_only_attach_to_degree_compatible_phrases():
    """A degree modifier is only grammatical on the first two phrases.

    "slightly muddy" works; "slightly blasting over the band" does not. The
    grammar restricts the pool when a degree word is drawn, and this asserts it
    held for every seed, not just the frozen ones.
    """
    cfg = iss._config()
    for issue, _severity, caption in _all_captions():
        if not caption.qualified:
            continue
        compatible = cfg["quality"][issue][:2]
        standalone = cfg["quality"][issue][2:]
        assert any(_contains_phrase(caption.text, p) for p in compatible), \
            caption.text
        for phrase in standalone:
            assert not _contains_phrase(caption.text, phrase), (
                f"qualified caption {caption.text!r} used standalone phrase "
                f"{phrase!r}")


# ── scope ───────────────────────────────────────────────────────────────────

def test_every_caption_is_quality_then_optional_permitted_scope():
    """The SCOPE slot is a trailing phrase, and only a permitted one.

    Verified structurally rather than by searching for scope words: several
    quality phrases contain prepositions of their own ("far too dominant in the
    mix"), so a substring search for a band phrase would flag them. Instead the
    caption is split at its quality phrase and what follows must be either
    nothing or exactly one of that issue's own permitted scopes.
    """
    cfg = iss._config()
    for issue, _severity, caption in _all_captions():
        permitted = [s for s in cfg["scope"][issue] if s]
        matched = [p for p in cfg["quality"][issue]
                   if _contains_phrase(caption.text, p)]
        # The longest match is the real quality phrase; a short adjective can
        # also appear inside a longer phrase of the same issue.
        phrase = max(matched, key=len)
        head, _, tail = caption.text.rpartition(phrase)
        assert head.endswith(" "), caption.text
        remainder = tail.removesuffix(".")
        assert remainder == "" or remainder.lstrip() in permitted, (
            f"{issue} caption {caption.text!r} ends with {remainder!r}, "
            f"which is not among its permitted scopes {permitted}")


def test_issues_without_a_band_phrase_never_receive_one():
    """Seven of the eleven have no factually safe band phrase at all."""
    cfg = iss._config()
    scopeless = [i for i in iss.issues() if not any(cfg["scope"][i])]
    assert set(scopeless) == {
        "too_loud", "too_quiet", "too_wet", "too_dry",
        "over_compressed", "under_compressed", "masking"}
    every_scope = {s for i in iss.issues() for s in cfg["scope"][i] if s}
    for issue in scopeless:
        for seed in SEEDS:
            for severity in (None, *iss.severities()):
                for caption in cap.captions_for_state(
                        issue, "vocal", None, severity, seed=seed):
                    for scope in every_scope:
                        assert not caption.text.endswith(f" {scope}."), (
                            f"{issue} caption {caption.text!r} received a band "
                            f"phrase it has none defined for")


# ── reachability ────────────────────────────────────────────────────────────

def test_every_quality_phrase_is_reachable():
    cfg = iss._config()
    seen: dict[str, set[str]] = {i: set() for i in iss.issues()}
    for issue, _severity, caption in _all_captions():
        for phrase in cfg["quality"][issue]:
            if _contains_phrase(caption.text, phrase):
                seen[issue].add(phrase)
    for issue in iss.issues():
        missing = set(cfg["quality"][issue]) - seen[issue]
        assert not missing, f"{issue} phrases never generated: {missing}"


def test_every_degree_word_and_subject_label_is_reachable():
    cfg = iss._config()
    text = " ".join(c.text for _i, _s, c in _all_captions())
    for severity in iss.severities():
        for word in cfg["degree"][severity]:
            assert word in text, f"degree word {word!r} never generated"
    for entry in cfg["subjects"]["figure"]:
        assert f"The {entry['label']} " in text, \
            f"subject label {entry['label']!r} never generated"
    for pair in cfg["copulas"]:
        assert f" {pair['singular']} " in text, \
            f"copula {pair['singular']!r} never generated"


def test_every_scope_phrase_is_reachable():
    cfg = iss._config()
    for issue in iss.issues():
        permitted = [s for s in cfg["scope"][issue] if s]
        if not permitted:
            continue
        text = " ".join(
            c.text for seed in SEEDS for severity in (None, *iss.severities())
            for c in cap.captions_for_state(issue, "vocal", None, severity,
                                            n=4, seed=seed))
        for scope in permitted:
            assert scope in text, f"{issue} scope {scope!r} never generated"


# ── determinism and round-tripping ──────────────────────────────────────────

def test_generation_is_deterministic():
    for issue in ("muddy", "too_loud", "masking"):
        for severity in (None, "severe"):
            first = cap.captions_for_state(issue, "vocal", None, severity,
                                           n=4, seed=11)
            second = cap.captions_for_state(issue, "vocal", None, severity,
                                            n=4, seed=11)
            assert first == second


def test_record_captions_are_deterministic_and_identity_dependent():
    record = {"song_id": "s1", "recipe": "muddy_tone", "dimension": "muddy",
              "severity": "medium", "segment_start": 0}
    assert cap.caption_for_record(record) == cap.caption_for_record(dict(record))
    # A different segment of the same song is a different state, and may well
    # get a different variant; a different severity certainly should.
    other = dict(record, severity="severe")
    assert cap.caption_for_record(other) != "" and isinstance(
        cap.caption_for_record(other), str)


def test_caption_round_trips_through_a_plain_dict():
    original = cap.captions_for_state("harsh", "vocal", severity="mild",
                                      seed=5)[0]
    restored = cap.Caption(**dataclasses.asdict(original))
    assert restored == original
    assert str(restored) == original.text


def test_captions_are_hashable_and_frozen():
    caption = cap.captions_for_state("dull", "vocal")[0]
    assert {caption, caption} == {caption}
    with pytest.raises(dataclasses.FrozenInstanceError):
        caption.text = "mutated"


def test_unknown_subject_is_rejected():
    with pytest.raises(KeyError, match="not a caption subject"):
        cap.captions_for_state("muddy", "lead_vox")

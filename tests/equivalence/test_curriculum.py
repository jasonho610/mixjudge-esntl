"""Phase 2 equivalence: the curriculum and its captions, against the source.

Every assertion here compares the public package with
`tests/fixtures/golden/curriculum.json`, frozen from the research
implementation. A failure means this package diverged from the code the
paper's numbers came from — not that it disagrees with itself.
"""

from __future__ import annotations

import pytest

from mixjudge.curriculum import captions as cap
from mixjudge.curriculum import issues as iss

pytestmark = pytest.mark.equivalence


# ── vocabulary ──────────────────────────────────────────────────────────────

def test_issue_list_and_order(golden_curriculum):
    """Panel order is load-bearing, so this is an ordered comparison."""
    assert list(iss.issues()) == golden_curriculum["issues"]
    assert len(iss.issues()) == 11


def test_states_are_the_eleven_issues_plus_clean(golden_curriculum):
    assert list(iss.states()) == [*golden_curriculum["issues"], "clean"]
    assert len(iss.states()) == 12


def test_severities(golden_curriculum):
    assert list(iss.severities()) == golden_curriculum["severities"]
    assert list(iss.severities()) == ["mild", "medium", "severe"]


def test_opposite_map_matches_source(golden_curriculum):
    expected = golden_curriculum["direction_pair"]
    actual = {i: iss.opposite_of(i) for i in iss.issues()
              if iss.opposite_of(i) is not None}
    assert actual == expected


def test_five_opposite_pairs_covering_ten_issues():
    pairs = iss.opposite_pairs()
    assert len(pairs) == 5
    poled = {i for p in pairs for i in p.poles}
    assert len(poled) == 10
    assert {p.axis for p in pairs} == {
        "level", "body", "brightness", "space", "dynamics"}


def test_masking_has_no_opposite_and_is_the_only_one(golden_curriculum):
    """Not a missing entry: the paper declines to force a symmetric label."""
    assert iss.opposite_of("masking") is None
    assert iss.axis_of("masking") is None
    assert list(iss.unpaired_issues()) == ["masking"]
    assert "masking" not in golden_curriculum["direction_pair"]


def test_opposition_is_symmetric():
    for issue in iss.issues():
        rival = iss.opposite_of(issue)
        if rival is not None:
            assert iss.opposite_of(rival) == issue


def test_unknown_issue_is_rejected_not_guessed():
    with pytest.raises(KeyError, match="not a curriculum issue"):
        iss.require_issue("to_loud")
    with pytest.raises(KeyError, match="not a curriculum issue"):
        iss.opposite_of("clean")


# ── anchors ─────────────────────────────────────────────────────────────────

def test_anchor_text_and_order(golden_curriculum):
    assert iss.anchors() == golden_curriculum["anchors"]
    assert list(iss.anchors()) == golden_curriculum["issues"]


def test_clean_anchor_is_the_first_clean_caption(golden_curriculum):
    """The source uses `CLEAN_CAPTIONS[0]` as the clean sentence."""
    assert iss.clean_anchor() == golden_curriculum["clean_captions"][0]


def test_anchors_carry_no_severity_language():
    """An anchor must be a fixed axis, so it cannot encode a strength."""
    degree_words = {w for words in
                    (iss._config()["degree"][s] for s in iss.severities())
                    for w in words}
    for issue, anchor in iss.anchors().items():
        lowered = anchor.lower()
        for word in degree_words:
            assert word not in lowered, f"{issue} anchor contains {word!r}"


def test_anchor_panel_pairs_issues_with_anchors_in_order():
    panel = iss.anchor_panel()
    assert [i for i, _ in panel] == list(iss.issues())
    assert [a for _, a in panel] == list(iss.anchors().values())


# ── evaluation templates ────────────────────────────────────────────────────

def test_eval_templates_match_source(golden_curriculum):
    assert iss.eval_templates() == golden_curriculum["eval_templates"]


def test_eval_template_lookup_covers_every_issue_and_severity():
    for issue in iss.issues():
        for severity in iss.severities():
            assert iss.eval_template(issue, severity)
    assert iss.eval_template("clean") == iss.eval_template("muddy", "clean")


def test_eval_templates_are_disjoint_from_training_captions():
    """The two pools must not overlap; a shared sentence makes retrieval
    measure in-distribution recall for one checkpoint and generalization for
    another, which is the metric artifact the research repository records.
    """
    training = set()
    for issue in iss.issues():
        for severity in (None, *iss.severities()):
            for seed in range(6):
                for caption in cap.captions_for_state(
                        issue, "vocal", None, severity, n=4, seed=seed):
                    training.add(caption.text)
    training |= set(cap.clean_captions())
    overlap = training & set(iss.eval_templates().values())
    assert not overlap, f"query text shared with training captions: {overlap}"


# ── caption generation ──────────────────────────────────────────────────────

def test_generated_captions_match_source_exactly(golden_curriculum):
    """The whole frozen grid: 11 issues x 4 severity settings x 3 seeds."""
    checked = 0
    for key, expected in golden_curriculum["make_captions"].items():
        issue, severity, seed = key.split("|")
        severity = None if severity == "None" else severity
        actual = cap.captions_for_state(issue, "vocal", None, severity,
                                        n=4, seed=int(seed))
        assert [c.text for c in actual] == [v["text"] for v in expected], key
        assert [c.qualified for c in actual] == [v["qualified"]
                                                 for v in expected], key
        checked += 1
    assert checked == 11 * 4 * 3


def test_record_captions_match_source_exactly(golden_curriculum):
    for case in golden_curriculum["caption_for"]:
        assert cap.caption_for_record(case["record"]) == case["caption"], \
            case["record"]


def test_slot_swap_negatives_match_source_exactly(golden_curriculum):
    for key, expected in golden_curriculum["slot_swap_negatives"].items():
        issue, subject = key.split("|")
        actual = cap.slot_swap_negatives(issue, subject, seed=0)
        assert set(actual) == set(expected), key
        for kind, variants in expected.items():
            assert [c.text for c in actual[kind]] == [v["text"]
                                                      for v in variants]
            assert [c.qualified for c in actual[kind]] == [v["qualified"]
                                                           for v in variants]


def test_masking_has_no_direction_swap_negative():
    negatives = cap.slot_swap_negatives("masking")
    assert "direction_swap" not in negatives
    assert set(negatives) == {"issue_swap", "subject_swap"}


def test_paper_and_internal_subject_spellings_agree():
    """`vocal` and `figure` must produce identical captions, not merely
    similar ones: the internal spelling is part of the RNG seed.
    """
    for issue in iss.issues():
        a = cap.captions_for_state(issue, "vocal", severity="medium", seed=3)
        b = cap.captions_for_state(issue, "figure", severity="medium", seed=3)
        assert [c.text for c in a] == [c.text for c in b]
    assert ([c.text for c in cap.captions_for_state("muddy", "backing")]
            == [c.text for c in cap.captions_for_state("muddy", "bed")])

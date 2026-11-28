"""Caption generation: the frame grammar that pairs text with every state.

Paper, Section 2:

    Each retained state receives a template-generated caption following
    "The [subject] [is/sounds] [optional degree] [quality] [optional scope]."
    After the issue and severity are chosen, the generator samples subjects,
    degree words, issue phrases, and scopes from a fixed lexicon.

Captions are template-generated and never model-written. Generation is
deterministic twice over: `captions_for_state` seeds a local RNG from the
state's own identity, and `caption_for_record` picks among the resulting
variants by an MD5 of the record's identifying fields. Regenerating a corpus
reproduces the same captions, and nothing depends on iteration order or a
global RNG.

**Subject naming.** The research implementation calls the two subjects
`figure` (the vocal) and `bed` (the backing), and those literals are part of
the RNG seed string, so changing them would change every caption. This module
accepts the paper's words — `vocal` and `backing` — and normalizes them to the
internal spellings before seeding. Both spellings work.

**The subject is always the vocal** for corpus records, regardless of which
stem the DSP actually touched. `masking_static` boosts a competing backing
stem, and the caption still names the vocal: the caption describes the audible
problem with the vocal, not the signal path that produced it.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from mixjudge.curriculum import issues as iss

#: Paper vocabulary → the research implementation's internal subject keys.
#: The internal spelling is load-bearing: it appears in the RNG seed string.
_SUBJECT_KEYS = {
    "vocal": "figure",
    "backing": "bed",
    # The internal spellings, accepted so code ported from the research
    # implementation keeps working unchanged.
    "figure": "figure",
    "bed": "bed",
}

#: How many attempts `captions_for_state` makes before returning short.
_MAX_TRIES = 60


@dataclass(frozen=True)
class Caption:
    """One generated caption.

    `qualified` records whether a degree word was used. It is not cosmetic: a
    qualified caption is severity-specific, and only the first two quality
    phrases of an issue are degree-compatible, so `qualified` also tells you
    which half of the lexicon the phrase came from.
    """

    text: str
    qualified: bool

    def __str__(self) -> str:
        return self.text


def _subject_key(subject: str) -> str:
    try:
        return _SUBJECT_KEYS[subject]
    except KeyError:
        raise KeyError(
            f"{subject!r} is not a caption subject; expected 'vocal' or "
            f"'backing' (or the internal 'figure'/'bed')") from None


def _pick_idx(key: str, n: int) -> int:
    """Deterministic index from a key's MD5.

    Not a hash for security — a stable choice function. `hash()` is salted per
    process and would give a different caption on every run.
    """
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n


def captions_for_state(
    issue: str,
    subject: str = "vocal",
    obj: str | None = None,
    severity: str | None = None,
    n: int = 4,
    seed: int = 0,
) -> list[Caption]:
    """Generate up to `n` distinct caption variants for one curriculum state.

    Roughly half the variants carry a degree word when `severity` is given;
    with `severity=None` none do, which is how the degree-neutral captions used
    as hard negatives are produced.

    The RNG is seeded from `"{issue}|{subject}|{obj}|{severity}|{seed}"`, so the
    variants depend only on those five values. Duplicates are discarded, and
    the loop gives up after 60 attempts, so an issue with a small lexicon and a
    single scope option can legitimately return fewer than `n`.

    Args:
        issue: one of the 11 issue labels.
        subject: `"vocal"` or `"backing"`.
        obj: the second party, for a relational frame. Unused by the submitted
            curriculum — every live recipe is vocal-subject — but it is part of
            the seed string, so it is kept rather than dropped.
        severity: `"mild"`, `"medium"`, `"severe"`, or None for degree-neutral.
        n: how many distinct variants to aim for.
        seed: mixed into the RNG seed string.

    Returns:
        Up to `n` `Caption`s, in generation order.
    """
    iss.require_issue(issue)
    if severity is not None:
        iss.require_severity(severity)
    subject_key = _subject_key(subject)

    cfg = iss._config()
    subjects = cfg["subjects"][subject_key]
    copulas = cfg["copulas"]
    quality = cfg["quality"][issue]
    scopes = cfg["scope"][issue]

    # Seeded exactly as the research implementation seeds it, including the
    # literal "None" that an absent obj or severity contributes. The sequence
    # of RNG calls below is likewise in the source's order; reordering any of
    # them changes every caption this function produces.
    rng = random.Random(f"{issue}|{subject_key}|{obj}|{severity}|{seed}")

    out: list[Caption] = []
    seen: set[str] = set()
    tries = 0
    while len(out) < n and tries < _MAX_TRIES:
        tries += 1
        entry = rng.choice(subjects)
        label, plural = entry["label"], entry["plural"]
        subj = f"The {label}"
        # Short-circuit matters: with severity None, rng.random() is never
        # called, which keeps the stream aligned with the source.
        qualified = severity is not None and rng.random() < 0.5
        degree = f"{rng.choice(cfg['degree'][severity])} " if qualified else ""
        # A degree word combines only with a plain adjective, which is what the
        # first two lexicon entries are. Later entries are standalone phrases:
        # "slightly blasting over the band" is not English.
        pool = quality[:2] if qualified else quality
        scope = rng.choice(scopes)
        scope = f" {scope}" if scope else ""
        copula = rng.choice(copulas)["plural" if plural else "singular"]
        text = f"{subj} {copula} {degree}{rng.choice(pool)}{scope}."
        if text not in seen:
            seen.add(text)
            out.append(Caption(text=text, qualified=qualified))
    return out


def clean_captions() -> tuple[str, ...]:
    """The caption pool for the clean state.

    These name no issue and carry no severity word. The first of them is also
    the clean anchor `q_0` that issue evidence subtracts.
    """
    return tuple(iss._config()["clean_captions"])


def caption_for_record(record: dict) -> str:
    """The caption for one corpus record — the entry point generation uses.

    Pure string formatting over `(song_id, recipe, dimension, severity,
    segment_start)`. It reads no audio and runs no DSP, so a corpus's captions
    can be regenerated without re-rendering it.

    Args:
        record: a corpus record carrying at least `dimension`. `clean` records
            key off `(song_id, recipe)`; degraded records additionally use
            `severity` and `segment_start`.

    Returns:
        One caption string.

    Raises:
        ValueError: if the grammar produced no variant for this state, which
            would mean the lexicon and the state disagree rather than that the
            record is unusual.
    """
    song_id = record.get("song_id", "")
    recipe = record.get("recipe", "")
    dimension = record.get("dimension", "")
    severity = record.get("severity")
    segment_start = record.get("segment_start", "")

    if dimension == iss.CLEAN:
        key = f"{song_id}:{recipe}:clean"
        pool = clean_captions()
        return pool[_pick_idx(key, len(pool))]

    key = f"{song_id}:{recipe}:{severity}:{segment_start}"
    seed = int(hashlib.md5(key.encode()).hexdigest(), 16) % (2 ** 31)
    variants = captions_for_state(dimension, subject="vocal", obj=None,
                                  severity=severity, n=4, seed=seed)
    if not variants:
        raise ValueError(
            f"the caption grammar produced no variant for dimension="
            f"{dimension!r} severity={severity!r}")
    return variants[_pick_idx(key, len(variants))].text


def slot_swap_negatives(
    issue: str,
    subject: str = "vocal",
    obj: str | None = None,
    n_each: int = 2,
    seed: int = 0,
) -> dict[str, list[Caption]]:
    """Hard negatives, built by swapping exactly one slot of a valid positive.

    Three kinds, each a minimally different caption that should *not* describe
    the state:

    - `direction_swap` — the opposite issue on the same axis. Absent for
      `masking`, which has no named opposite; that is the correct behavior, not
      a gap.
    - `issue_swap` — a different issue, drawn from neither this issue nor its
      opposite.
    - `subject_swap` — the same issue attributed to the other party.

    Negatives are only ever produced this way. Writing a negative freehand
    risks a sentence that is wrong for reasons other than the one slot under
    test, which would make it useless as a hard negative.
    """
    iss.require_issue(issue)
    subject_key = _subject_key(subject)
    opposite = iss.opposite_of(issue)

    negatives: dict[str, list[Caption]] = {}
    if opposite is not None:
        negatives["direction_swap"] = captions_for_state(
            opposite, subject_key, None, None, n_each, seed)

    others = [i for i in iss.issues() if i != issue and i != opposite]
    rng = random.Random(f"issue|{issue}|{seed}")
    negatives["issue_swap"] = captions_for_state(
        rng.choice(others), subject_key, None, None, n_each, seed)

    other_subject = "bed" if subject_key == "figure" else "figure"
    negatives["subject_swap"] = captions_for_state(
        issue, other_subject, None, None, n_each, seed)
    return negatives


__all__ = [
    "Caption", "captions_for_state", "clean_captions", "caption_for_record",
    "slot_swap_negatives",
]

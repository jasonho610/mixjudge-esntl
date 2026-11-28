"""Menu selection: using issue evidence to choose a processing treatment.

Paper, Section 4.3:

    For each raw vocal, we render the same fixed menu of 31 processing
    candidates: no edit, 18 single-control settings spanning gain, low- and
    mid-band equalization, compression, and reverb, and 12 two-control
    combinations drawn from the same operations. Thus, each candidate is the
    audible outcome of a particular processing treatment and is evaluated
    against the same backing.

    Only after selection do we reveal the professionally processed vocal.

That last sentence is the design. The model never sees the professional
version; it ranks candidates on its own issue evidence alone, and the
professional version appears only in grading. Anything that consults the target
during selection is measuring a different thing.

---

## What this demonstrates, and what it does not

It demonstrates that issue evidence trained on *synthetic* degradations remains
informative for ordering *real* processing outcomes relative to a held-out
professional version. That is a transfer result.

It is **not** continuous optimization. The menu is fixed, bounded, and
discrete, and the selection is one-shot. Separate experiments on continuous
channel-strip optimization exist in the research archive and are deliberately
not part of this package — reading menu selection as a differentiable mixing
system would misstate the paper.

It is also **not** a claim that the professional version is uniquely correct.
It is one realization among many; approaching it is evidence of transfer, not
of optimality.

## Reading the metrics against chance

Chance is not zero for any of these. On the paper's evaluation set the closer
rate floors near **.380** rather than .500, and median recovery floors at
**−.291** — a uniform random pick is *worse* than no edit, because most of the
menu makes things worse. A recovery of 0 means no improvement, 1 reaches the
menu's oracle, and below 0 moves away from the professional version.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mixjudge.inference.distance import acoustic_distance
from mixjudge.inference.evidence import POLICIES, evidence_policies

#: The five processing controls and their grids, in the order the research
#: implementation applies them: level first, space last.
#:
#: Signed values are deliberate — a candidate can push a control the wrong way,
#: which is what makes the menu a genuine choice rather than a severity dial.
CHAIN = (
    ("gain_db", (-6.0, -3.0, 0.0, 3.0, 6.0)),
    ("lowshelf", (-6.0, -3.0, 0.0, 3.0, 6.0)),   # 250 Hz
    ("bell", (-6.0, -3.0, 0.0, 3.0, 6.0)),        # at the vocal's own peak
    ("comp", (0.0, 2.0, 4.0, 8.0)),               # threshold drop, dB
    ("reverb", (0.0, 0.08, 0.15, 0.25)),          # wet level
)

#: The control pairs that form the two-control candidates. Three pairs, each
#: taking the first two non-zero settings of both controls: 3 × 2 × 2 = 12.
COMBOS = (("gain_db", "comp"), ("lowshelf", "bell"), ("comp", "reverb"))

#: The menu's size. Asserted rather than assumed: 1 + 18 + 12.
MENU_SIZE = 31

#: Where the mid-band bell is centred — the vocal's own loudest 1/3-octave
#: band in this range, so the control lands where the source has energy.
BELL_SEARCH_HZ = (700.0, 5000.0)

#: Recovery is winsorized to this range before a mean is taken.
#:
#: The magnitude of recovery is not meaningful when the denominator is small,
#: but its sign is. A clip whose menu barely improves on no edit can produce a
#: recovery of −27 for a pick that is merely bad, purely because there was
#: little improvement available to be a fraction of. Winsorizing keeps the
#: failure and drops the artefact. **Report the median**; the winsorized mean
#: is a shape check, never a headline.
RECOVERY_CLIP = (-2.0, 1.0)

NO_EDIT = "no_edit"


@dataclass
class Selection:
    """One clip's menu, the pick, and how it graded.

    `distances` and everything derived from them are filled in only by
    `grade`, after selection. A `Selection` straight out of `select` has them
    empty, which is the honest state: nothing has been revealed yet.
    """

    policy: str
    pick: str
    aggregates: dict[str, float]
    candidate_names: list[str]
    distances: dict[str, float] = field(default_factory=dict)
    oracle: str | None = None

    @property
    def is_no_edit(self) -> bool:
        return self.pick == NO_EDIT

    @property
    def distance_of_pick(self) -> float:
        return self.distances[self.pick]

    @property
    def distance_of_no_edit(self) -> float:
        return self.distances[NO_EDIT]

    @property
    def closer(self) -> bool:
        """Whether the pick landed closer to the professional than no edit."""
        return self.distance_of_pick < self.distance_of_no_edit - 1e-9

    @property
    def recovery(self) -> float:
        """`(D_0 − D_pick) / (D_0 − D_oracle)`.

        0 is no improvement, 1 reaches the menu's oracle, below 0 moves away.
        NaN when the menu offered no improvement at all to be a fraction of.
        """
        denominator = self.distance_of_no_edit - self.distances[self.oracle]
        if abs(denominator) <= 1e-9:
            return float("nan")
        return (self.distance_of_no_edit - self.distance_of_pick) / denominator

    @property
    def oracle_rank(self) -> int:
        """Where the true-closest candidate sits in this policy's ordering.

        1 means the model judged the oracle least problematic. Chance is
        `(menu + 1) / 2`, about 16 for a 31-candidate menu — so this says how
        close the model came, which `closer` alone does not.
        """
        order = sorted(self.candidate_names,
                       key=lambda n: self.aggregates[n])
        return order.index(self.oracle) + 1

    @property
    def rank_correlation(self) -> float:
        """Spearman ρ between aggregated evidence and distance, over the menu.

        The paper's `ρ_menu`. It asks whether the model orders the *whole*
        menu sensibly, not just whether its top pick was lucky.
        """
        from scipy.stats import spearmanr
        scores = [self.aggregates[n] for n in self.candidate_names]
        truth = [self.distances[n] for n in self.candidate_names]
        return float(spearmanr(scores, truth).correlation)

    def __repr__(self) -> str:
        tail = (f", D={self.distance_of_pick:.2f}" if self.distances else "")
        return (f"Selection({self.policy} evidence -> {self.pick}{tail})")


def bell_frequency(vocal: np.ndarray, sample_rate: int = 44_100) -> float:
    """Where the mid-band bell is centred for this vocal.

    Its loudest 1/3-octave band between 700 Hz and 5 kHz, so the control acts
    where the source actually has energy rather than at a fixed guess.
    """
    from mixjudge.curriculum.measurements import peak_band
    return peak_band(vocal, sample_rate, *BELL_SEARCH_HZ)


def candidate_settings() -> dict[str, dict[str, float]]:
    """Every candidate's control settings, by name. 31 of them.

    Built from `CHAIN` and `COMBOS` rather than listed, so the menu cannot
    drift from the controls it is made of.
    """
    base = {control: 0.0 for control, _ in CHAIN}
    settings: dict[str, dict[str, float]] = {NO_EDIT: dict(base)}

    grids = dict(CHAIN)
    for control, values in CHAIN:
        for value in values:
            if value == 0.0:
                continue
            candidate = dict(base)
            candidate[control] = value
            settings[f"{control}={value}"] = candidate

    for first, second in COMBOS:
        for a in [v for v in grids[first] if v != 0.0][:2]:
            for b in [v for v in grids[second] if v != 0.0][:2]:
                candidate = dict(base)
                candidate[first] = a
                candidate[second] = b
                settings[f"{first}={a},{second}={b}"] = candidate
    return settings


def render_candidate(vocal: np.ndarray, settings: dict[str, float],
                     bell_hz: float,
                     sample_rate: int = 44_100) -> np.ndarray:
    """Render one candidate: the control chain applied to the raw vocal.

    Order matters and is the research implementation's: shelf, bell,
    compressor, reverb as a pedalboard chain, then gain applied afterwards as
    a plain multiply.
    """
    from pedalboard import (Compressor, HighShelfFilter, LowShelfFilter,
                            Pedalboard, PeakFilter, Reverb)

    effects = []
    if settings["lowshelf"] != 0.0:
        effects.append(LowShelfFilter(cutoff_frequency_hz=250.0,
                                      gain_db=settings["lowshelf"], q=0.7))
    if settings["bell"] != 0.0:
        effects.append(PeakFilter(cutoff_frequency_hz=bell_hz,
                                  gain_db=settings["bell"], q=1.2))
    if settings["comp"] > 0.0:
        effects.append(Compressor(threshold_db=-18.0 - settings["comp"],
                                  ratio=4.0, attack_ms=15.0,
                                  release_ms=150.0))
    if settings["reverb"] > 0.0:
        effects.append(Reverb(room_size=0.5, damping=0.4,
                              wet_level=settings["reverb"], dry_level=0.5))

    out = np.asarray(vocal, dtype=np.float32)
    if effects:
        out = Pedalboard(effects)(out, sample_rate=sample_rate)
    if settings["gain_db"] != 0.0:
        out = out * 10 ** (settings["gain_db"] / 20)
    return out.astype(np.float32)


def build_menu(vocal: np.ndarray, sample_rate: int = 44_100,
               bell_hz: float | None = None) -> dict[str, np.ndarray]:
    """Render the full fixed menu for one raw vocal. 31 candidates.

    The same menu for every clip and every system, which is what makes the
    comparison across systems meaningful.
    """
    vocal = np.asarray(vocal, dtype=np.float32).reshape(-1)
    if vocal.size == 0:
        raise ValueError("cannot build a menu from an empty vocal")
    if bell_hz is None:
        bell_hz = bell_frequency(vocal, sample_rate)

    menu = {name: render_candidate(vocal, settings, bell_hz, sample_rate)
            for name, settings in candidate_settings().items()}
    if len(menu) != MENU_SIZE:
        raise AssertionError(
            f"the menu must hold {MENU_SIZE} candidates, built {len(menu)}")
    return menu


def select(aggregates: dict[str, float], policy: str = "mean") -> Selection:
    """Choose the candidate with the lowest aggregate evidence.

    Args:
        aggregates: one aggregate per candidate name, from
            `aggregate_menu`.
        policy: `"mean"` or `"max"`.

    Ties break on the candidate name, so a tie is resolved the same way every
    run rather than by dictionary order.
    """
    if policy not in POLICIES:
        raise KeyError(
            f"{policy!r} is not a selection policy; the paper reports "
            f"{' and '.join(POLICIES)}")
    if not aggregates:
        raise ValueError("no candidates to select from")
    names = sorted(aggregates)
    pick = min(names, key=lambda n: (aggregates[n], n))
    return Selection(policy=policy, pick=pick, aggregates=dict(aggregates),
                     candidate_names=names)


def aggregate_menu(evidence_by_candidate: dict[str, dict[str, float]],
                   policy: str = "mean") -> dict[str, float]:
    """Collapse each candidate's issue evidence to one number."""
    return {name: evidence_policies(evidence)[policy]
            for name, evidence in evidence_by_candidate.items()}


def grade(selection: Selection, menu: dict[str, np.ndarray],
          professional: np.ndarray, sample_rate: int = 44_100) -> Selection:
    """Reveal the professional version and grade the selection.

    Called **after** `select`, never before: the model must not see the target.

    Returns the same `Selection`, with distances and the oracle filled in.
    """
    if set(menu) != set(selection.candidate_names):
        raise ValueError(
            "the menu and the selection disagree about which candidates "
            "exist; they must come from the same render")
    distances = {name: acoustic_distance(audio, professional, sample_rate)
                 for name, audio in menu.items()}
    selection.distances = distances
    selection.oracle = min(distances, key=lambda n: (distances[n], n))
    return selection


def summarize(selections: list[Selection]) -> dict:
    """Aggregate graded selections into the paper's three menu metrics.

    - `closer_rate` — `C`, the proportion whose pick beat no edit.
    - `rank_correlation` — `ρ_menu`, averaged over clips.
    - `recovery_median` — `R_med`, the median over per-clip recovery.

    The **median** is the headline for recovery. `recovery_mean_winsorized` is
    a shape check; the raw mean is reported for completeness and should not be
    quoted, because a small denominator destroys it.
    """
    if not selections:
        raise ValueError("no selections to summarize")
    recoveries = np.array([s.recovery for s in selections], dtype=np.float64)
    finite = np.isfinite(recoveries)
    return {
        "n_clips": len(selections),
        "closer_rate": float(np.mean([s.closer for s in selections])),
        "noop_rate": float(np.mean([s.is_no_edit for s in selections])),
        "recovery_median": float(np.nanmedian(recoveries)),
        "recovery_mean_winsorized": float(
            np.nanmean(np.clip(recoveries, *RECOVERY_CLIP))),
        "recovery_mean_raw": float(np.nanmean(recoveries)),
        "recovery_n_nonfinite": int((~finite).sum()),
        "rank_correlation": float(
            np.nanmean([s.rank_correlation for s in selections])),
        "oracle_rank_median": float(
            np.median([s.oracle_rank for s in selections])),
        "oracle_rank_top1": float(
            np.mean([s.oracle_rank == 1 for s in selections])),
        "oracle_rank_chance": (MENU_SIZE + 1) / 2,
        "recovery_denominator": "D_no_edit - D_oracle",
    }


__all__ = [
    "CHAIN", "COMBOS", "MENU_SIZE", "BELL_SEARCH_HZ", "RECOVERY_CLIP",
    "NO_EDIT", "Selection",
    "bell_frequency", "candidate_settings", "render_candidate", "build_menu",
    "select", "aggregate_menu", "grade", "summarize",
]

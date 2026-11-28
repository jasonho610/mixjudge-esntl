"""Integration: the phases chained together, as a reader would use them.

Each test walks one complete path rather than checking one function. They are
what catches an interface that is individually correct but does not compose —
a grouping module whose `Group` the loss module cannot index, say.

Nothing here needs the released weights. The one path that does — scoring real
audio — is covered by `tests/equivalence/test_model.py` and
`tests/equivalence/test_inference.py`.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from mixjudge.curriculum import captions as cap
from mixjudge.curriculum import grouping as G
from mixjudge.curriculum import issues as iss
from mixjudge.curriculum import recipes as R
from mixjudge.curriculum import targets as T
from mixjudge.curriculum import validation as V
from mixjudge.inference import distance as D
from mixjudge.inference import evidence as E
from mixjudge.inference import menu_selection as M
from mixjudge.losses import objective as O
from mixjudge.model.relational_fusion import RelationalFusion, issue_similarity

SR = 44_100

#: Which fixture pair reaches each recipe's accepting branch. Four recipes need
#: something other than the default vocal and backing — the fixtures were
#: designed against the recipes' own gates, so routing is part of using them.
ACCEPTING_INPUTS = {
    "muddy_clash": ("vocal_full", "backing_lowmid"),
    "thin_body_deficit": ("vocal_mid_body", "backing_full"),
    "over_compressed": ("vocal_dynamic", "backing_full"),
    "over_compressed_parallel": ("vocal_dynamic", "backing_full"),
    "too_dry_dereverb": ("vocal_reverberant", "backing_full"),
}


def render_for(recipe, issue, severity, signals):
    """Apply one recipe on whichever fixtures reach its accepting branch."""
    vocal_name, backing_name = ACCEPTING_INPUTS.get(
        recipe, ("vocal_full", "backing_full"))
    vocal = signals.signal(vocal_name)

    if recipe == "masking_static":
        stems = signals.masking_stems()
        return R.apply_recipe(issue, recipe, severity, vocal,
                              signals.sum_stems(stems), SR, stems=stems,
                              measure_result=False)
    if recipe == "too_dry_dereverb":
        return R.apply_recipe(issue, recipe, severity, vocal,
                              signals.signal(backing_name), SR,
                              dry_vocal=signals.vocal_full(),
                              measure_result=False)
    return R.apply_recipe(issue, recipe, severity, vocal,
                          signals.signal(backing_name), SR, seed=0,
                          measure_result=False)


# ── curriculum generation ───────────────────────────────────────────────────

def test_render_a_state_and_caption_it(signals):
    """The generation path: pick an issue, render it, caption the result.

    This is what `scripts/generate.py` does per record in the research
    implementation, minus the corpus plumbing.
    """
    vocal, backing = signals.vocal_full(), signals.backing_full()
    produced = []

    for issue in iss.issues():
        for recipe in R.recipes_for(issue):
            for severity in iss.severities():
                result = render_for(recipe, issue, severity, signals)
                if not result.eligible:
                    continue

                record = {"song_id": "fixture", "segment_start": 0,
                          "recipe": recipe, "severity": severity,
                          "dimension": issue}
                caption = cap.caption_for_record(record)
                assert caption and caption.endswith(".")
                # The caption must name this issue and no other.
                cfg = iss._config()
                assert any(p in caption for p in cfg["quality"][issue]), \
                    f"{caption!r} does not name {issue}"
                produced.append((recipe, severity, caption))

    # Every recipe reached at least one accepted, captioned state.
    assert {r for r, _, _ in produced} == set(R.all_recipes())


def test_a_rendered_state_is_well_formed_and_measurable(signals):
    result = R.apply_recipe("muddy", "muddy_tone", "severe",
                            signals.vocal_full(), signals.backing_full(), SR)
    assert result.eligible
    assert not V.state_problems(result, SR, expected_samples=signals.N)
    assert result.measurements["vocal_lufs"] < 0
    assert result.parameters["wet_ratio"] == 1.0


# ── training batch to loss ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus():
    records = []
    for song in ("a", "b", "c", "d"):
        for segment in (0, 441000):
            records.append({"song_id": song, "segment_start": segment,
                            "recipe": "clean", "severity": "clean",
                            "dimension": "clean"})
            for issue in iss.issues():
                for recipe in sorted(R.REGISTRY[issue]):
                    for severity in iss.severities():
                        records.append({
                            "song_id": song, "segment_start": segment,
                            "recipe": recipe, "severity": severity,
                            "dimension": issue})
    return records


def test_batch_to_objective(corpus):
    """Group a corpus, build its targets, and compute the objective on it.

    The composition test that matters: `Group.members` must index the records
    the loss module is handed, the panel order must line up with the anchor
    scores, and the whole thing must produce one finite differentiable scalar.
    """
    groups = G.build_groups(corpus, random.Random(42), balance_recipes=True)
    assert groups

    # Flatten one batch the way a trainer would: the groups' members in order.
    batch_indices = [i for group in groups for i in group.members]
    batch_records = [corpus[i] for i in batch_indices]
    position = {i: p for p, i in enumerate(batch_indices)}

    n = len(batch_records)
    rng = np.random.default_rng(0)

    def unit(shape):
        a = rng.standard_normal(shape)
        return torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                            dtype=torch.float32)

    audio = unit((n, 512)).requires_grad_(True)
    text = unit((n, 512))
    anchors = unit((11, 512))
    anchor_scores = issue_similarity(audio, anchors)

    breakdown = O.full_objective(audio, text, anchor_scores, batch_records,
                                 groups, batch_index=position)
    breakdown.check_decomposition()
    assert torch.isfinite(breakdown.total)

    # Every group kind that is present contributed to its own term.
    kinds = {g.kind for g in groups}
    if G.SEVERITY_GROUP in kinds:
        assert breakdown.counts["ranking_pairs"] > 0
        assert float(breakdown.terms["ranking"].detach()) > 0
    if G.COMPARISON_GROUP in kinds:
        assert breakdown.counts["selectivity_constraints"] > 0

    breakdown.total.backward()
    assert torch.all(torch.isfinite(audio.grad))
    assert torch.any(audio.grad != 0)


def test_targets_and_groups_agree_about_the_batch(corpus):
    """A target matrix built over a batch must mark its groups' states."""
    groups = G.build_groups(corpus, random.Random(7))
    batch = [corpus[i] for group in groups for i in group.members]
    targets = T.siglip_targets(batch)

    assert targets.shape == (len(batch), len(batch))
    # Every clean state in the batch is positive with every other clean state,
    # across clips — the cross-clip positive the objective depends on.
    clean_rows = [p for p, r in enumerate(batch) if r["recipe"] == "clean"]
    assert len(clean_rows) == len(groups)
    for i in clean_rows:
        for j in clean_rows:
            assert targets[i, j] == 1.0


def test_a_severity_group_feeds_the_ranking_loss(corpus):
    """The ladder's order must survive from grouping into the loss."""
    from mixjudge.losses.ranking import ranking_loss

    groups = G.build_groups(corpus, random.Random(1), severity_fraction=1.0)
    group = groups[0]
    ranks = T.severity_ranks(group, corpus)
    assert ranks == sorted(ranks)

    # Scores that already respect the order cost almost nothing; reversed
    # scores cost more.
    good = torch.tensor([float(r) for r in ranks]) * 4.0
    bad = torch.flip(good, dims=[0])
    assert float(ranking_loss(good, ranks)) < float(ranking_loss(bad, ranks))


# ── inference ───────────────────────────────────────────────────────────────

def test_fusion_to_evidence_to_selection(signals):
    """The inference path with a randomly-initialized model.

    No checkpoint: this verifies the *plumbing* composes — slot embeddings to
    a state embedding, to similarities, to evidence, to a pick, to a grade.
    The numbers are meaningless, which is the point of keeping it separate from
    the equivalence suite.
    """
    torch.manual_seed(0)
    fusion = RelationalFusion().eval()
    rng = np.random.default_rng(0)

    vocal = signals.vocal_full()
    professional = signals.vocal_reverberant()
    menu = M.build_menu(vocal, SR)
    assert len(menu) == 31

    def fake_slots(seed):
        a = rng.standard_normal((1, 512))
        return torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                            dtype=torch.float32)

    anchors = torch.nn.functional.normalize(torch.randn(11, 512), dim=-1)
    clean_query = torch.nn.functional.normalize(torch.randn(1, 512), dim=-1)

    evidence_by_candidate = {}
    with torch.no_grad():
        for name in menu:
            state = fusion(fake_slots(0), fake_slots(1), fake_slots(2))
            similarities = dict(zip(iss.issues(),
                                    issue_similarity(state, anchors)[0]
                                    .tolist()))
            clean = float(issue_similarity(state, clean_query)[0, 0])
            evidence_by_candidate[name] = E.issue_evidence(similarities, clean)

    aggregates = M.aggregate_menu(evidence_by_candidate, policy="mean")
    selection = M.select(aggregates, policy="mean")
    assert selection.pick in menu
    assert selection.distances == {}

    M.grade(selection, menu, professional, SR)
    assert np.isfinite(selection.distance_of_pick)
    assert selection.oracle in menu
    assert 1 <= selection.oracle_rank <= 31
    assert np.isfinite(selection.rank_correlation)

    summary = M.summarize([selection])
    assert summary["n_clips"] == 1
    assert summary["oracle_rank_chance"] == 16.0


def test_the_oracle_is_the_truly_closest_candidate(signals):
    """Grading must identify the right oracle, independently of any model."""
    vocal = signals.vocal_full()
    professional = signals.vocal_reverberant()
    menu = M.build_menu(vocal, SR)
    distances = {n: D.acoustic_distance(a, professional, SR)
                 for n, a in menu.items()}

    selection = M.select({n: 0.0 for n in menu})
    M.grade(selection, menu, professional, SR)
    assert selection.oracle == min(distances, key=lambda n: (distances[n], n))
    assert selection.distances[selection.oracle] == min(distances.values())


def test_a_degraded_state_can_be_rendered_scored_and_graded(signals):
    """Curriculum and inference compose: degrade, then measure the damage.

    Uses the acoustic distance rather than the model, so it asserts something
    true without weights: a severe degradation moves a clip measurably away
    from its own clean version, and more so than a mild one.
    """
    vocal, backing = signals.vocal_full(), signals.backing_full()
    distances = {}
    for severity in iss.severities():
        result = R.apply_recipe("muddy", "muddy_tone", severity, vocal,
                                backing, SR, measure_result=False)
        assert result.eligible
        distances[severity] = D.acoustic_distance(result.vocal, vocal, SR)

    assert distances["mild"] < distances["medium"] < distances["severe"], \
        distances
    assert distances["mild"] > 0


# ── the documented reading of the whole thing ───────────────────────────────

def test_the_package_surface_is_importable_and_consistent():
    """Every public module imports, and the vocabulary agrees across them."""
    assert len(iss.issues()) == 11
    assert len(R.all_recipes()) == 18
    assert list(R.REGISTRY) == list(iss.issues())
    assert len(E.POLICIES) == 2
    assert M.MENU_SIZE == 31
    assert len(D.OCTAVE_BANDS) == 8
    assert set(O.WEIGHTS) == {"state_matching", "ranking", "selectivity",
                              "opposite_issue"}
    # The anchor panel and the evidence panel are the same panel.
    assert list(iss.anchors()) == list(iss.issues())
    evidence = E.issue_evidence({i: 0.0 for i in iss.issues()}, 0.0)
    assert list(evidence) == list(iss.issues())

"""Phase 6 equivalence: the trained model, against the source implementation.

These tests need the released weights. They skip without
`MIXJUDGE_CLAP_CKPT` and `MIXJUDGE_MODEL_CKPT`, which is why every other
golden in this repository was built to avoid needing them.

The comparison is genuinely independent on the audio side: the golden was
generated through the research implementation's *vendored* copy of
`laion_clap`, while this package depends on the published release. Text
embeddings come out bit-identical; state embeddings agree to float32
accumulation noise, which is what `STATE_TOLERANCE` records.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from mixjudge.curriculum import issues as iss
from mixjudge.curriculum.recipes import apply_recipe
from mixjudge.model.relational_fusion import issue_similarity

pytestmark = [pytest.mark.equivalence, pytest.mark.needs_checkpoint]

#: Tolerance on a similarity or a state embedding component.
#:
#: Not bit-exactness, and the reason is specific: the audio path runs a
#: resampler, a mel transform, and a 72M-parameter Swin encoder in float32, and
#: this package reaches them through the published `laion-clap` while the
#: golden was produced through the research repository's vendored copy. Two
#: independent copies accumulate in different orders. Measured worst case
#: across all ten golden states is 4.6e-07.
STATE_TOLERANCE = 5e-06


def _hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(
        tensor.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest()


def _state_audio(want: dict, signals):
    """Rebuild one golden state's audio from the fixtures."""
    vocal = signals.signal(want["vocal"])
    backing = signals.signal(want["backing"])
    if want["recipe"] is None:
        return vocal, backing
    result = apply_recipe(want["issue"], want["recipe"], want["severity"],
                          vocal, backing, signals.SR, seed=0,
                          measure_result=False)
    assert result.eligible, (
        f"{want['recipe']}/{want['severity']} was rejected on the fixture: "
        f"{result.reason}")
    return result.vocal, result.backing


# ── the checkpoint ──────────────────────────────────────────────────────────

def test_checkpoint_is_the_one_the_golden_used(checkpoints, golden_model):
    from mixjudge.model.checkpoint import sha256_file
    clap, model = checkpoints
    assert sha256_file(model) == golden_model["checkpoint_sha256"], (
        "a different MixJudge checkpoint than the golden was generated from")
    assert sha256_file(clap) == golden_model["clap_backbone_sha256"], (
        "a different CLAP backbone than the golden was generated from")


def test_checkpoint_loads_with_no_unexpected_or_missing_weights(
        checkpoints, golden_model):
    """The plan's first required test, stated precisely.

    `strict=False` is necessary — a checkpoint legitimately omits the frozen
    encoder weights, which come from the CLAP backbone instead. So the
    assertion is about the keys that matter: every trained weight in the
    checkpoint found a home, and no fusion or role parameter was left on its
    initialization.
    """
    from mixjudge.model.checkpoint import load_checkpoint
    from mixjudge.model.mixjudge import MixJudge

    clap, model_path = checkpoints
    info = load_checkpoint(model_path)
    model = MixJudge(
        clap, embed_dim=info.embed_dim, fusion_hidden=info.fusion_hidden,
        unfreeze_text_layers=info.unfreeze_text_layers,
        unfreeze_audio_layers=info.unfreeze_audio_layers)
    missing, unexpected = model.load_state_dict(info.state_dict, strict=False)

    assert not list(unexpected), (
        f"{len(unexpected)} trained weight(s) were discarded: "
        f"{list(unexpected)[:5]}")
    left_behind = [k for k in missing if k.startswith(("fusion.", "role_"))]
    assert not left_behind, f"fusion/role weights not loaded: {left_behind}"
    # Everything still missing must be frozen encoder weight supplied by CLAP.
    assert all(k.startswith("backbone.") for k in missing), \
        f"unexpected missing keys: {[k for k in missing if not k.startswith('backbone.')]}"


def test_checkpoint_state_dict_matches_the_golden_inventory(checkpoints,
                                                            golden_model):
    from mixjudge.model.checkpoint import load_checkpoint
    _clap, model_path = checkpoints
    info = load_checkpoint(model_path)
    assert sorted(info.state_dict) == golden_model["state_dict_keys"]
    assert len(info.state_dict) == golden_model["n_state_dict_tensors"]
    for key, shape in golden_model["state_dict_shapes"].items():
        assert list(info.state_dict[key].shape) == shape, key


def test_checkpoint_args_match_the_golden(checkpoints, golden_model):
    """The submitted hyperparameters, read from the weights' own record."""
    from mixjudge.model.checkpoint import load_checkpoint
    _clap, model_path = checkpoints
    info = load_checkpoint(model_path)
    recorded = golden_model["checkpoint_args"]
    for key in ("seed", "epochs", "lr", "text_lr", "audio_lr", "fusion_hidden",
                "fusion_variant", "lora_r", "loss", "lam_ord", "lam_sel",
                "lam_comp", "dim_balance", "groups_per_batch",
                "unfreeze_text_layers", "unfreeze_audio_layers"):
        if key in recorded:
            assert info.args.get(key) == recorded[key], key


def test_the_submitted_architecture_is_what_loads(checkpoints, golden_model):
    """2560 -> 2048 -> 1024 -> 512, read from the weights themselves."""
    from mixjudge.model.checkpoint import load_checkpoint
    _clap, model_path = checkpoints
    info = load_checkpoint(model_path)
    assert info.embed_dim == golden_model["embed_dim"] == 512
    assert info.fusion_hidden == 2048
    assert list(info.state_dict["fusion.net.0.weight"].shape) == [2048, 2560]
    assert list(info.state_dict["fusion.net.3.weight"].shape) == [1024, 2048]
    assert list(info.state_dict["fusion.net.6.weight"].shape) == [512, 1024]


# ── text embeddings ─────────────────────────────────────────────────────────

def test_anchor_panel_is_bit_identical_to_the_source(mixjudge_model,
                                                     golden_model):
    """The text tower reproduces exactly, across two independent CLAP copies."""
    panel = mixjudge_model.embed_text(
        [anchor for _, anchor in iss.anchor_panel()])
    assert _hash(panel) == golden_model["anchor_panel_sha256"]


def test_clean_anchor_is_bit_identical_to_the_source(mixjudge_model,
                                                     golden_model):
    clean = mixjudge_model.embed_text([iss.clean_anchor()])[0]
    assert _hash(clean) == golden_model["clean_anchor_sha256"]


def test_the_clean_sentence_is_the_one_the_source_used(golden_model):
    assert iss.clean_anchor() == golden_model["clean_sentence"]


def test_anchor_order_matches_the_source(golden_model):
    assert list(iss.issues()) == golden_model["anchor_names"]


# ── state embeddings and scores ─────────────────────────────────────────────

def test_state_embeddings_match_the_source(mixjudge_model, golden_model,
                                           signals):
    worst = 0.0
    for want in golden_model["states"]:
        vocal, backing = _state_audio(want, signals)
        state = mixjudge_model.embed_state(vocal, backing)
        head = np.asarray(want["state_embedding_head"], dtype=np.float64)
        delta = float(np.max(np.abs(state[:8].numpy() - head)))
        worst = max(worst, delta)
        assert delta < STATE_TOLERANCE, (
            f"{want['recipe']}/{want['severity']}: state embedding differs by "
            f"{delta:.3e}")
        assert float(state.norm()) == pytest.approx(
            want["state_embedding_norm"], abs=1e-5)
    assert worst < STATE_TOLERANCE


def test_issue_similarities_match_the_source(mixjudge_model, golden_model,
                                             signals):
    """The quantity everything downstream is computed from."""
    worst = 0.0
    for want in golden_model["states"]:
        vocal, backing = _state_audio(want, signals)
        scores = mixjudge_model.score_issues(vocal, backing)
        assert set(scores) == set(want["per_issue_similarity"])
        for issue, expected in want["per_issue_similarity"].items():
            delta = abs(scores[issue] - expected)
            worst = max(worst, delta)
            assert delta < STATE_TOLERANCE, (
                f"{want['recipe']}/{want['severity']} {issue}: "
                f"{scores[issue]:.9f} against {expected:.9f}")
    assert worst < STATE_TOLERANCE


def test_clean_similarity_matches_the_source(mixjudge_model, golden_model,
                                             signals):
    clean_anchor = mixjudge_model.embed_text([iss.clean_anchor()])[0]
    for want in golden_model["states"]:
        vocal, backing = _state_audio(want, signals)
        state = mixjudge_model.embed_state(vocal, backing)
        similarity = float(clean_anchor @ state)
        assert similarity == pytest.approx(want["clean_similarity"],
                                           abs=STATE_TOLERANCE)


def test_issue_ordering_matches_the_source(mixjudge_model, golden_model,
                                           signals):
    """Ordering, not only values — it is what menu selection consumes.

    Issues whose similarities sit within tolerance of each other are allowed
    to swap, since their order is not determined at this precision.
    """
    for want in golden_model["states"]:
        vocal, backing = _state_audio(want, signals)
        scores = mixjudge_model.score_issues(vocal, backing)
        expected = want["per_issue_similarity"]
        ours = sorted(scores, key=lambda i: -scores[i])
        theirs = sorted(expected, key=lambda i: -expected[i])
        for position, (a, b) in enumerate(zip(ours, theirs)):
            if a != b:
                assert abs(expected[a] - expected[b]) < STATE_TOLERANCE, (
                    f"{want['recipe']}/{want['severity']}: rank {position} is "
                    f"{a} here and {b} in the source, and they are "
                    f"{abs(expected[a] - expected[b]):.3e} apart — a real "
                    f"ordering difference")


def test_scoring_through_the_public_api_agrees_with_score_issues(
        mixjudge_model, signals):
    """`score` and `score_issues` must not disagree about the same query."""
    vocal, backing = signals.vocal_full(), signals.backing_full()
    panel = iss.anchor_panel()
    direct = mixjudge_model.score(vocal, backing,
                                  [anchor for _, anchor in panel])
    by_issue = mixjudge_model.score_issues(vocal, backing)
    for (issue, _), score in zip(panel, direct):
        assert float(score) == pytest.approx(by_issue[issue], abs=1e-6)

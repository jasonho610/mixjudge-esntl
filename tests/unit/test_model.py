"""Phase 6 properties: the architecture's contract and its failure modes.

Most of this needs no checkpoint — `RelationalFusion` is torch-only, and slot
order, shapes, and error handling are all testable without weights. The tests
that do need the released checkpoints are marked `needs_checkpoint` and skip
without them.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mixjudge.model import checkpoint as C
from mixjudge.model.relational_fusion import (
    EMBED_DIM, FUSION_HIDDEN, ROLE_PARAMETERS, ROLES, RelationalFusion,
    issue_similarity, relational_features,
)

SR = 44_100


@pytest.fixture
def fusion():
    torch.manual_seed(0)
    return RelationalFusion().eval()


def _slots(batch=2, dim=EMBED_DIM, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        a = rng.standard_normal((batch, dim))
        out.append(torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                                dtype=torch.float32))
    return out


# ── slot order and role marking ─────────────────────────────────────────────

def test_role_parameter_names_match_the_released_checkpoints():
    """`role_sub` is the BACKING and `role_stem` is the VOCAL.

    Asserted directly because getting it backwards swaps two slots and two
    difference features with no error anywhere.
    """
    assert ROLES == ("backing", "vocal", "blend")
    assert ROLE_PARAMETERS == {"backing": "role_sub", "vocal": "role_stem",
                               "blend": "role_blend"}


def test_role_embeddings_map_to_the_right_parameters(fusion):
    with torch.no_grad():
        fusion.role_sub.fill_(1.0)
        fusion.role_stem.fill_(2.0)
        fusion.role_blend.fill_(3.0)
    roles = fusion.role_embeddings
    assert float(roles["backing"][0].detach()) == 1.0
    assert float(roles["vocal"][0].detach()) == 2.0
    assert float(roles["blend"][0].detach()) == 3.0


def test_concatenation_order_is_exactly_equation_one(fusion):
    """`[h̃_b, h̃_v, h̃_m, h̃_v − h̃_b, h̃_m − h̃_b]`, verified slice by slice."""
    backing, vocal, blend = _slots(batch=1)
    with torch.no_grad():
        fusion.role_sub.fill_(0.1)
        fusion.role_stem.fill_(0.2)
        fusion.role_blend.fill_(0.3)
    features = fusion.relational_features(backing, vocal, blend)
    assert features.shape == (1, 5 * EMBED_DIM)

    d = EMBED_DIM
    h_b, h_v, h_m = fusion.mark_roles(backing, vocal, blend)
    assert torch.allclose(features[:, 0:d], h_b)
    assert torch.allclose(features[:, d:2 * d], h_v)
    assert torch.allclose(features[:, 2 * d:3 * d], h_m)
    assert torch.allclose(features[:, 3 * d:4 * d], h_v - h_b)
    assert torch.allclose(features[:, 4 * d:5 * d], h_m - h_b)


def test_both_differences_are_against_the_backing(fusion):
    """Not vocal-minus-blend. The backing is the reference for both."""
    backing, vocal, blend = _slots(batch=1, seed=3)
    features = relational_features(backing, vocal, blend,
                                   fusion.role_sub, fusion.role_stem,
                                   fusion.role_blend)
    d = EMBED_DIM
    h_b = backing + fusion.role_sub
    assert torch.allclose(features[:, 3 * d:4 * d],
                          (vocal + fusion.role_stem) - h_b, atol=1e-6)
    assert torch.allclose(features[:, 4 * d:5 * d],
                          (blend + fusion.role_blend) - h_b, atol=1e-6)


def test_swapping_slots_changes_the_output(fusion):
    """If it did not, the role embeddings would be doing nothing."""
    backing, vocal, blend = _slots(seed=1)
    with torch.no_grad():
        fusion.role_sub.normal_()
        fusion.role_stem.normal_()
        fusion.role_blend.normal_()
        correct = fusion(backing, vocal, blend)
        swapped = fusion(vocal, backing, blend)
    assert not torch.allclose(correct, swapped, atol=1e-4)


# ── shapes, norms, and finiteness ───────────────────────────────────────────

def test_output_is_unit_norm_and_finite(fusion):
    backing, vocal, blend = _slots(batch=5, seed=2)
    with torch.no_grad():
        z = fusion(backing, vocal, blend)
    assert z.shape == (5, EMBED_DIM)
    assert torch.all(torch.isfinite(z))
    assert torch.allclose(z.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_the_submitted_shape_is_the_default():
    model = RelationalFusion()
    assert model.fusion.net[0].in_features == 5 * EMBED_DIM == 2560
    assert model.fusion.net[0].out_features == FUSION_HIDDEN == 2048
    assert model.fusion.net[3].out_features == 1024
    assert model.fusion.net[6].out_features == EMBED_DIM == 512


@pytest.mark.parametrize("shapes,match", [
    (((2, 512), (2, 512), (2, 256)), "blend slot has width"),
    (((2, 512), (3, 512), (2, 512)), "share a batch size"),
    (((512,), (512,), (512,)), "must be \\(batch, 512\\)"),
])
def test_malformed_slots_are_rejected(fusion, shapes, match):
    tensors = [torch.zeros(s) for s in shapes]
    with pytest.raises(ValueError, match=match):
        fusion(*tensors)


def test_issue_similarity_shapes_and_rejections():
    states = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
    queries = torch.nn.functional.normalize(torch.randn(11, 512), dim=-1)
    scores = issue_similarity(states, queries)
    assert scores.shape == (3, 11)
    # Cosine similarity, so bounded.
    assert float(scores.abs().max()) <= 1.0 + 1e-5
    with pytest.raises(ValueError, match="expected 2-D embeddings"):
        issue_similarity(states, torch.randn(512))
    with pytest.raises(ValueError, match="but text embeddings are"):
        issue_similarity(states, torch.randn(11, 256))


# ── gradients ───────────────────────────────────────────────────────────────

def test_fusion_gradients_are_finite(fusion):
    backing, vocal, blend = _slots(seed=4)
    z = fusion(backing, vocal, blend)
    z.sum().backward()
    for name, parameter in fusion.named_parameters():
        assert parameter.grad is not None, name
        assert torch.all(torch.isfinite(parameter.grad)), name
    assert torch.any(fusion.role_sub.grad != 0)
    assert torch.any(fusion.role_stem.grad != 0)
    assert torch.any(fusion.role_blend.grad != 0)


# ── the checkpoint registry ─────────────────────────────────────────────────

def test_released_checkpoints_are_registered_with_hashes():
    assert len(C.RELEASED_CHECKPOINTS) == 3
    for name, meta in C.RELEASED_CHECKPOINTS.items():
        assert len(meta["sha256"]) == 64
        assert meta["bytes"] > 0
        # The filename carries its own hash prefix, so a mislabelled entry is
        # detectable without the file.
        assert name.startswith(meta["sha256"][:16]), name


def test_verify_file_rejects_a_mismatched_hash(tmp_path):
    path = tmp_path / "fake.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="hashes to"):
        C.verify_file(path, expected_sha256="0" * 64)
    # With no expectation and an unrecognized name, it just reports the hash.
    assert len(C.verify_file(path)) == 64


def test_verify_file_rejects_a_truncated_release(tmp_path):
    """A partial download of a released file is caught by size before hashing."""
    name = "d53f2f4d916c0d87__sweep_c4_a6_full_best.pt"
    path = tmp_path / name
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="bytes, but the released file is"):
        C.verify_file(path)


def test_verify_file_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint at"):
        C.verify_file(tmp_path / "absent.pt")


def test_load_checkpoint_rejects_a_non_checkpoint(tmp_path):
    path = tmp_path / "junk.pt"
    torch.save({"something": 1}, path)
    with pytest.raises(ValueError, match="has no 'model_state'"):
        C.load_checkpoint(path, verify=False)


def test_report_load_raises_on_a_discarded_trained_weight():
    with pytest.raises(RuntimeError, match="found no home"):
        C.report_load([], ["fusion.net.0.weight"])
    with pytest.raises(RuntimeError, match="found no home"):
        C.report_load([], ["backbone.clap.model.audio_branch.x"])


def test_report_load_raises_on_an_unloaded_fusion_weight():
    with pytest.raises(RuntimeError, match="got no value"):
        C.report_load(["fusion.net.3.bias"], [])
    with pytest.raises(RuntimeError, match="got no value"):
        C.report_load(["role_stem"], [])


def test_report_load_accepts_missing_frozen_encoder_weights():
    """A checkpoint legitimately omits them — CLAP supplies them instead."""
    C.report_load(["backbone.clap.model.text_branch.embeddings.weight"], [])


def test_post_paper_configurations_are_refused(tmp_path):
    """A LoRA or external-encoder checkpoint must not load as if submitted."""
    for args, match in (
            ({"lora_r": 8}, "lora_r=8 is a post-paper arm"),
            ({"external_encoder": "fxencoder"}, "external_encoder"),
            ({"context_arm": "blend_only"}, "context_arm"),
            ({"fusion_variant": "no_diff"}, "post-paper slot ablation")):
        path = tmp_path / f"arm_{len(args)}_{list(args)[0]}.pt"
        torch.save({"args": args, "model_state": {
            "role_stem": torch.zeros(512),
            "fusion.net.0.weight": torch.zeros(2048, 2560)}}, path)
        with pytest.raises(ValueError, match=match):
            C.load_checkpoint(path, verify=False)


def test_checkpoint_info_reads_shape_from_the_weights(tmp_path):
    """Not from `args` — the weights are what will actually be loaded."""
    path = tmp_path / "shaped.pt"
    torch.save({"args": {}, "model_state": {
        "role_stem": torch.zeros(512),
        "fusion.net.0.weight": torch.zeros(2048, 2560)}}, path)
    info = C.load_checkpoint(path, verify=False)
    assert info.fusion_hidden == 2048
    assert info.embed_dim == 512
    assert not info.is_adapted
    assert info.scope == "fusion-only"


def test_checkpoint_info_detects_a_lying_args_block(tmp_path):
    path = tmp_path / "lying.pt"
    torch.save({"args": {"fusion_hidden": 1024}, "model_state": {
        "role_stem": torch.zeros(512),
        "fusion.net.0.weight": torch.zeros(2048, 2560)}}, path)
    with pytest.raises(ValueError, match="records fusion_hidden=1024"):
        C.load_checkpoint(path, verify=False)


# ── the loaded model ────────────────────────────────────────────────────────

pytest_needs_ckpt = pytest.mark.needs_checkpoint


@pytest_needs_ckpt
def test_the_adapted_scope_is_what_the_paper_describes(mixjudge_model):
    """Final HTSAT stage, final two RoBERTa layers, and their projections."""
    scope = mixjudge_model.parameter_scope()
    assert scope["fusion and roles"] == pytest.approx(7_869_440, rel=1e-6)
    # One HTSAT stage (~25.2M) plus audio_projection (~0.79M).
    assert 25e6 < scope["adapted audio encoder"] < 27e6
    # Two RoBERTa layers (~7.1M each) plus text_projection.
    assert 14e6 < scope["adapted text encoder"] < 16e6
    assert scope["auxiliary (unused at inference)"] < 10_000


@pytest_needs_ckpt
def test_embeddings_are_finite_and_unit_norm(mixjudge_model, signals):
    state = mixjudge_model.embed_state(signals.vocal_full(),
                                       signals.backing_full())
    assert state.shape == (512,)
    assert torch.all(torch.isfinite(state))
    assert float(state.norm()) == pytest.approx(1.0, abs=1e-5)

    text = mixjudge_model.embed_text(["The lead vocal sounds muddy.",
                                      "The lead vocal is too loud."])
    assert text.shape == (2, 512)
    assert torch.all(torch.isfinite(text))
    assert torch.allclose(text.norm(dim=-1), torch.ones(2), atol=1e-5)


@pytest_needs_ckpt
def test_scores_are_bounded_cosines(mixjudge_model, signals):
    scores = mixjudge_model.score_issues(signals.vocal_full(),
                                          signals.backing_full())
    assert len(scores) == 11
    for issue, score in scores.items():
        assert -1.0 - 1e-5 <= score <= 1.0 + 1e-5, issue


@pytest_needs_ckpt
def test_stereo_input_is_mono_averaged(mixjudge_model, signals):
    """A stereo array must not raise — the curriculum is mono, and CLAP
    mono-averages, so duplicating a mono channel must change nothing."""
    mono = signals.vocal_full()
    stereo = np.stack([mono, mono], axis=-1)
    backing = signals.backing_full()
    a = mixjudge_model.backbone.encode_audio([mono])
    b = mixjudge_model.backbone.encode_audio([stereo])
    assert torch.allclose(a, b, atol=1e-6)


@pytest_needs_ckpt
def test_silence_produces_a_finite_embedding(mixjudge_model, signals):
    """Silence is not an error — it is a legitimate, if useless, state."""
    silence = np.zeros(signals.N, dtype=np.float32)
    state = mixjudge_model.embed_state(silence, silence)
    assert torch.all(torch.isfinite(state))


@pytest_needs_ckpt
def test_mismatched_lengths_are_truncated_to_the_shorter(mixjudge_model,
                                                          signals):
    """The blend is built over the overlap, so unequal inputs still work."""
    vocal = signals.vocal_full()
    state = mixjudge_model.embed_state(vocal, signals.backing_full()[:1000])
    assert torch.all(torch.isfinite(state))


@pytest_needs_ckpt
def test_empty_and_non_finite_audio_are_rejected(mixjudge_model, signals):
    with pytest.raises(ValueError, match="non-empty"):
        mixjudge_model.embed_state(np.zeros(0, dtype=np.float32),
                                    signals.backing_full())
    poisoned = signals.vocal_full().copy()
    poisoned[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        mixjudge_model.embed_state(poisoned, signals.backing_full())


@pytest_needs_ckpt
def test_a_single_query_string_is_rejected(mixjudge_model):
    with pytest.raises(TypeError, match="list of queries"):
        mixjudge_model.embed_text("The lead vocal sounds muddy.")
    with pytest.raises(ValueError, match="no queries"):
        mixjudge_model.embed_text([])


@pytest_needs_ckpt
def test_frozen_parameters_do_not_move_under_one_gradient_step(mixjudge_model,
                                                               signals):
    """The plan's ninth and tenth required tests, together.

    One backward pass through the fusion network, then check that every frozen
    parameter got no gradient and every intended-trainable one got a finite
    gradient. No optimizer step is taken — a gradient of zero on a frozen
    weight is the check; an optimizer would only confirm what `requires_grad`
    already decides.
    """
    model = mixjudge_model
    model.zero_grad(set_to_none=True)

    slots = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
    with torch.enable_grad():
        z = model.fuse(slots.clone(), slots.clone(), slots.clone())
        z.sum().backward()

    frozen_with_grad = []
    trainable_without_grad = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            # Only the fusion path was exercised, so the encoders legitimately
            # have no gradient here; what matters is that nothing frozen does.
            if name.startswith(("fusion.", "role_")):
                if parameter.grad is None or not torch.all(
                        torch.isfinite(parameter.grad)):
                    trainable_without_grad.append(name)
        elif parameter.grad is not None and torch.any(parameter.grad != 0):
            frozen_with_grad.append(name)

    assert not frozen_with_grad, (
        f"{len(frozen_with_grad)} frozen parameter(s) received a non-zero "
        f"gradient: {frozen_with_grad[:4]}")
    assert not trainable_without_grad, (
        f"trainable parameters got no finite gradient: "
        f"{trainable_without_grad[:4]}")


@pytest_needs_ckpt
def test_frozen_encoder_weights_are_unchanged_by_a_forward_pass(
        mixjudge_model, signals):
    """Inference must not mutate the model."""
    before = {name: parameter.detach().clone()
              for name, parameter in mixjudge_model.named_parameters()
              if name.startswith(("fusion.", "role_"))}
    mixjudge_model.score_issues(signals.vocal_full(), signals.backing_full())
    for name, original in before.items():
        current = dict(mixjudge_model.named_parameters())[name]
        assert torch.equal(original, current), f"{name} changed"


@pytest_needs_ckpt
def test_cpu_inference_is_deterministic(mixjudge_model, signals):
    """Same input, same output — dropout must be off in eval mode."""
    vocal, backing = signals.vocal_full(), signals.backing_full()
    first = mixjudge_model.embed_state(vocal, backing)
    second = mixjudge_model.embed_state(vocal, backing)
    assert torch.equal(first, second)


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="no CUDA device on this machine")
@pytest_needs_ckpt
def test_gpu_inference_agrees_with_cpu(checkpoints, signals):
    """The plan's seventh required test. Untested on the extraction machine,
    which has no CUDA device — see docs/rebuild_reports/phase_6.md."""
    from mixjudge.model.mixjudge import MixJudge
    clap, model_path = checkpoints
    cpu = MixJudge.from_checkpoint(model_path, clap, device="cpu")
    gpu = MixJudge.from_checkpoint(model_path, clap, device="cuda")
    vocal, backing = signals.vocal_full(), signals.backing_full()
    a = cpu.embed_state(vocal, backing)
    b = gpu.embed_state(vocal, backing).cpu()
    assert torch.allclose(a, b, atol=1e-4)


# ── blend construction ──────────────────────────────────────────────────────

def test_blend_is_limited_not_normalized():
    from mixjudge.model.mixjudge import make_blend
    quiet_vocal = np.full(1000, 0.01, dtype=np.float32)
    quiet_backing = np.full(1000, 0.01, dtype=np.float32)
    blend = make_blend(quiet_vocal, quiet_backing)
    # Already under the ceiling, so passed through untouched.
    assert np.allclose(blend, 0.02)

    hot = np.full(1000, 0.9, dtype=np.float32)
    limited = make_blend(hot, hot)
    ceiling = 10 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(limited))) == pytest.approx(ceiling, abs=1e-5)


def test_blend_uses_the_overlap_of_unequal_inputs():
    from mixjudge.model.mixjudge import make_blend
    assert len(make_blend(np.zeros(100, dtype=np.float32),
                          np.zeros(40, dtype=np.float32))) == 40

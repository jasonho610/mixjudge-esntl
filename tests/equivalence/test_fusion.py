"""Phase 6 equivalence: the fusion network, against the source, without CLAP.

`fuse_embeddings` consumes precomputed slot embeddings, so the novel part of
the architecture can be compared against the research implementation on a
machine with no encoder and no weights. That is why this golden exists
separately from `test_model.py`, which needs the released checkpoints.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from mixjudge.model.relational_fusion import (
    FusionMLP, relational_features,
)

pytestmark = pytest.mark.equivalence

TOL = 1e-6


def _hash(array) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def rebuilt(golden_fusion):
    """Reconstruct the golden's exact weights, roles, and slot embeddings.

    All three come from the same seeded NumPy stream the golden used, so this
    does not depend on torch's initializer staying byte-stable.
    """
    embed_dim = golden_fusion["embed_dim"]
    hidden = golden_fusion["fusion_hidden"]
    rng = np.random.default_rng(99)

    fusion = FusionMLP(in_dim=5 * embed_dim, hidden_dim=hidden,
                       out_dim=embed_dim, dropout=golden_fusion["dropout"])
    state = {}
    for name, parameter in fusion.named_parameters():
        state[name] = torch.tensor(
            rng.standard_normal(tuple(parameter.shape)) * 0.02,
            dtype=torch.float32)
    fusion.load_state_dict(state)
    fusion.eval()

    roles = {r: torch.tensor(rng.standard_normal(embed_dim) * 0.05,
                             dtype=torch.float32)
             for r in ("backing", "vocal", "blend")}

    slots = {}
    for r in ("backing", "vocal", "blend"):
        a = rng.standard_normal((3, embed_dim))
        slots[r] = torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                                dtype=torch.float32)
    return fusion, roles, slots, state


def test_the_golden_inputs_reproduce(golden_fusion, rebuilt):
    """If the inputs drifted, the comparison below would be meaningless."""
    fusion, roles, slots, state = rebuilt
    for name, tensor in state.items():
        assert _hash(tensor.numpy()) == golden_fusion["weight_sha256"][name], \
            name
        assert list(tensor.shape) == golden_fusion["weight_shapes"][name]
    for name, tensor in roles.items():
        assert _hash(tensor.numpy()) == golden_fusion["role_sha256"][name], name
    for name, tensor in slots.items():
        assert _hash(tensor.numpy()) == golden_fusion["slot_sha256"][name], name


def test_slot_and_concat_order_match_the_source(golden_fusion):
    assert golden_fusion["slot_order"] == ["backing", "vocal", "blend"]
    assert golden_fusion["concat_order"] == [
        "backing", "vocal", "blend", "vocal - backing", "blend - backing"]


def test_fused_state_embedding_matches_the_source(golden_fusion, rebuilt):
    fusion, roles, slots, _state = rebuilt
    features = relational_features(
        slots["backing"], slots["vocal"], slots["blend"],
        roles["backing"], roles["vocal"], roles["blend"])
    with torch.no_grad():
        z = torch.nn.functional.normalize(fusion(features), dim=-1)

    expected = np.asarray(golden_fusion["z_state"], dtype=np.float64)
    delta = float(np.max(np.abs(z.numpy() - expected)))
    assert delta < TOL, f"fused embedding differs by {delta:.3e}"


def test_fused_embeddings_are_unit_norm(golden_fusion, rebuilt):
    fusion, roles, slots, _state = rebuilt
    features = relational_features(
        slots["backing"], slots["vocal"], slots["blend"],
        roles["backing"], roles["vocal"], roles["blend"])
    with torch.no_grad():
        z = torch.nn.functional.normalize(fusion(features), dim=-1)
    norms = np.linalg.norm(z.numpy(), axis=-1)
    assert np.allclose(norms, golden_fusion["z_state_norms"], atol=1e-6)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_parameter_count_matches_the_source(golden_fusion, rebuilt):
    fusion, _roles, _slots, _state = rebuilt
    total = sum(p.numel() for p in fusion.parameters())
    assert total == golden_fusion["n_fusion_parameters"]


def test_the_submitted_shape(golden_fusion):
    """2560 -> 2048 -> 1024 -> 512, as the paper states."""
    shapes = golden_fusion["weight_shapes"]
    assert shapes["net.0.weight"] == [2048, 2560]
    assert shapes["net.3.weight"] == [1024, 2048]
    assert shapes["net.6.weight"] == [512, 1024]

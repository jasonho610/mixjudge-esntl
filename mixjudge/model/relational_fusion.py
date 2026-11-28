"""Role embeddings and the relational fusion network — the novel architecture.

Paper, Section 3, Equation 1:

    z_A = norm F([h̃_b, h̃_v, h̃_m, h̃_v − h̃_b, h̃_m − h̃_b])

    where norm(x) = x / ||x||₂ and h̃_r = h_r + e_r with e_r denoting a
    learnable role embedding. The intuition for forming role-marked slots and
    difference features is to expose how the vocal and resulting blend relate
    to the backing.

This module needs **torch only** — no CLAP, no checkpoint. It consumes the
three slot embeddings directly, which is deliberate: it makes the novel part of
the architecture testable, and comparable against the research implementation,
on a machine with no encoder and no weights.

**Slot order.** `(backing, vocal, blend)`. The research implementation's
`fuse_embeddings(h_s, h_x, h_m)` takes them in this same order but names them
submix, stem, and blend, so `role_sub` is the backing's embedding and
`role_stem` is the vocal's. Getting this backwards swaps two slots and two
difference features without any error.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

#: CLAP's projected embedding dimension.
EMBED_DIM = 512

#: The fusion network's hidden width in the submitted configuration, which
#: produces the paper's 2560 → 2048 → 1024 → 512.
FUSION_HIDDEN = 2048

#: Dropout inside the fusion network.
FUSION_DROPOUT = 0.1

#: The three audio roles, in slot order.
ROLES = ("backing", "vocal", "blend")

#: Role name → the parameter name the released checkpoints use.
ROLE_PARAMETERS = {
    "backing": "role_sub",
    "vocal": "role_stem",
    "blend": "role_blend",
}


def relational_features(
    backing: torch.Tensor, vocal: torch.Tensor, blend: torch.Tensor,
    role_backing: torch.Tensor, role_vocal: torch.Tensor,
    role_blend: torch.Tensor,
) -> torch.Tensor:
    """The 5-slot concatenation Equation 1 feeds to `F`.

    A free function rather than a method, so `RelationalFusion` and the full
    `MixJudge` can share one implementation without either owning the other's
    parameters — registering a shared submodule would duplicate every weight in
    the state dict and break checkpoint key coverage.

    Returns `(batch, 5 * embed_dim)`, ordered
    `[h~_b, h~_v, h~_m, h~_v - h~_b, h~_m - h~_b]`.

    Both differences are taken against the **backing**. That is what makes the
    features relational: a vocal is not too loud in isolation, only relative to
    what it sits against.
    """
    h_b = backing + role_backing
    h_v = vocal + role_vocal
    h_m = blend + role_blend
    return torch.cat([h_b, h_v, h_m, h_v - h_b, h_m - h_b], dim=-1)


def fuse_state(
    backing: torch.Tensor, vocal: torch.Tensor, blend: torch.Tensor,
    role_backing: torch.Tensor, role_vocal: torch.Tensor,
    role_blend: torch.Tensor, fusion: nn.Module,
) -> torch.Tensor:
    """Equation 1 end to end: role-mark, concatenate, fuse, normalize."""
    features = relational_features(backing, vocal, blend, role_backing,
                                   role_vocal, role_blend)
    return F.normalize(fusion(features), dim=-1)


def validate_slots(backing: torch.Tensor, vocal: torch.Tensor,
                   blend: torch.Tensor, embed_dim: int) -> None:
    """Raise unless the three slots are `(batch, embed_dim)` and agree."""
    for name, slot in zip(ROLES, (backing, vocal, blend)):
        if slot.ndim != 2:
            raise ValueError(
                f"{name} slot must be (batch, {embed_dim}), got "
                f"{tuple(slot.shape)}")
        if slot.shape[-1] != embed_dim:
            raise ValueError(
                f"{name} slot has width {slot.shape[-1]}, expected "
                f"{embed_dim}")
    if not backing.shape[0] == vocal.shape[0] == blend.shape[0]:
        raise ValueError(
            f"all three slots must share a batch size, got backing "
            f"{backing.shape[0]}, vocal {vocal.shape[0]}, blend "
            f"{blend.shape[0]}")


class FusionMLP(nn.Module):
    """Five role-marked slots to one state embedding.

    `in_dim → hidden → hidden // 2 → out_dim`, GELU between, dropout after each
    GELU. With `hidden=2048` that is the paper's 2048 and 1024 layers.

    The submodule is named `net` and its layers sit at indices 0, 3, and 6,
    matching the released checkpoints' parameter names exactly.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RelationalFusion(nn.Module):
    """Role embeddings plus the fusion network: everything after the encoders.

    Args:
        embed_dim: the encoder's projected dimension, 512 for CLAP HTSAT-base.
        fusion_hidden: 2048 in the submitted configuration.
        dropout: 0.1 in the submitted configuration.
    """

    #: How many slots the concatenation carries: three roles plus two
    #: differences.
    N_SLOTS = 5

    def __init__(self, embed_dim: int = EMBED_DIM,
                 fusion_hidden: int = FUSION_HIDDEN,
                 dropout: float = FUSION_DROPOUT):
        super().__init__()
        self.embed_dim = embed_dim
        # Named to match the released checkpoints. `role_sub` marks the
        # backing and `role_stem` marks the vocal; see the module docstring.
        self.role_sub = nn.Parameter(torch.zeros(embed_dim))
        self.role_stem = nn.Parameter(torch.zeros(embed_dim))
        self.role_blend = nn.Parameter(torch.zeros(embed_dim))
        self.fusion = FusionMLP(
            in_dim=self.N_SLOTS * embed_dim,
            hidden_dim=fusion_hidden,
            out_dim=embed_dim,
            dropout=dropout,
        )

    @property
    def role_embeddings(self) -> dict[str, torch.Tensor]:
        """The three role embeddings, by the paper's names."""
        return {"backing": self.role_sub, "vocal": self.role_stem,
                "blend": self.role_blend}

    def mark_roles(self, backing: torch.Tensor, vocal: torch.Tensor,
                   blend: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Add each slot's role embedding. Returns `(h̃_b, h̃_v, h̃_m)`."""
        return (backing + self.role_sub,
                vocal + self.role_stem,
                blend + self.role_blend)

    def relational_features(self, backing: torch.Tensor, vocal: torch.Tensor,
                            blend: torch.Tensor) -> torch.Tensor:
        """This instance's 5-slot concatenation. See `relational_features`."""
        return relational_features(backing, vocal, blend, self.role_sub,
                                   self.role_stem, self.role_blend)

    def forward(self, backing: torch.Tensor, vocal: torch.Tensor,
                blend: torch.Tensor) -> torch.Tensor:
        """The state embedding `z_A`, L2-normalized.

        Args:
            backing, vocal, blend: `(batch, embed_dim)` slot embeddings, in
                that order.

        Returns:
            `(batch, embed_dim)`, unit norm.
        """
        validate_slots(backing, vocal, blend, self.embed_dim)
        return fuse_state(backing, vocal, blend, self.role_sub, self.role_stem,
                          self.role_blend, self.fusion)


def issue_similarity(state_embeddings: torch.Tensor,
                     text_embeddings: torch.Tensor) -> torch.Tensor:
    """`s(A, q) = z_Aᵀ z_q` for every state against every query.

    Both inputs must already be L2-normalized, which `RelationalFusion.forward`
    and CLAP's encoders both guarantee — so this is a cosine similarity, and
    a matrix product is all it takes.

    Returns `(n_states, n_queries)`.
    """
    if state_embeddings.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError(
            f"expected 2-D embeddings, got {tuple(state_embeddings.shape)} "
            f"and {tuple(text_embeddings.shape)}")
    if state_embeddings.shape[-1] != text_embeddings.shape[-1]:
        raise ValueError(
            f"state embeddings are {state_embeddings.shape[-1]}-d but text "
            f"embeddings are {text_embeddings.shape[-1]}-d")
    return state_embeddings @ text_embeddings.T


__all__ = [
    "EMBED_DIM", "FUSION_HIDDEN", "FUSION_DROPOUT", "ROLES",
    "ROLE_PARAMETERS", "FusionMLP", "RelationalFusion",
    "relational_features", "fuse_state", "validate_slots", "issue_similarity",
]

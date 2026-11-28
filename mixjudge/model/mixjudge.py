"""MixJudge: CLAP encoders, role embeddings, and relational fusion.

Paper, Section 3. For a state `A = (b, v, m)` the model receives the backing
`b`, the vocal `v`, their blend `m`, and a text description `q` naming the
issue to judge, and returns `s(A, q) = z_Aᵀ z_q`.

Needs the `[model]` extra, which supplies the CLAP encoders:

    pip install 'mixjudge[model]'

The rest of the package does not import this module, so the curriculum, the
losses, and the evidence arithmetic all work without it.

---

## Two structural choices that are not free to change

**The wrapper hierarchy is `self.backbone.clap.model.…`**, matching the
released checkpoints' parameter names exactly. An adapted checkpoint carries 66
encoder tensors named `backbone.clap.model.audio_branch.…`, so renaming the
attribute would send every one of them to `unexpected` — and
`load_state_dict(strict=False)` would report that as a successful load of an
unadapted model.

**The auxiliary heads are constructed even though nothing reads them.** The
released checkpoints carry `dim_head` and `severity_head`, trained as auxiliary
objectives that the submitted inference path ignores. Building them (about 6k
parameters) is what lets the checkpoint load with zero unexpected keys, so the
loader's key-coverage check means something. They are never consulted by
`embed_state` or `score`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mixjudge.curriculum import issues as iss
from mixjudge.model.checkpoint import CheckpointInfo, load_checkpoint, report_load
from mixjudge.model.relational_fusion import (
    EMBED_DIM, FUSION_DROPOUT, FUSION_HIDDEN, FusionMLP, fuse_state,
    issue_similarity, validate_slots,
)

#: The pipeline's sample rate — what the curriculum renders at.
PIPELINE_SR = 44_100

#: CLAP's internal sample rate. Resampling happens at the model boundary.
CLAP_SR = 48_000

#: Peak ceiling the blend is limited to, in dBFS.
BLEND_CEILING_DB = -1.0


def make_blend(vocal: np.ndarray, backing: np.ndarray) -> np.ndarray:
    """The blend slot `m`: the sum, peak-limited to -1 dBFS.

    Limited rather than normalized: a sum that already sits below the ceiling
    is passed through untouched, so a quiet state does not get boosted and the
    level relationship the model is being asked about survives.
    """
    n = min(len(vocal), len(backing))
    blend = vocal[:n] + backing[:n]
    peak = float(np.max(np.abs(blend))) if n else 0.0
    ceiling = 10 ** (BLEND_CEILING_DB / 20.0)
    if peak > ceiling:
        blend = blend * (ceiling / peak)
    return blend.astype(np.float32)


class CLAPEncoders(nn.Module):
    """The frozen CLAP audio and text towers.

    Thin by design: it resamples, delegates, and L2-normalizes. The attribute
    name `clap` is load-bearing for checkpoint compatibility — see the module
    docstring.
    """

    def __init__(self, clap_checkpoint: str | Path, device: str = "cpu",
                 unfreeze_text_layers: int = 0,
                 unfreeze_audio_layers: int = 0):
        super().__init__()
        try:
            import laion_clap
        except ImportError as exc:
            raise ImportError(
                "MixJudge's encoders need LAION-CLAP: pip install "
                "'mixjudge[model]'. The curriculum, the losses, and the "
                "evidence arithmetic do not require it."
            ) from exc

        self.device_str = device
        self.embed_dim = EMBED_DIM

        clap = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base",
                                      tmodel="roberta")
        clap.load_ckpt(str(clap_checkpoint), verbose=False)
        clap.eval()
        for parameter in clap.parameters():
            parameter.requires_grad_(False)

        # Reconstruct the adaptation scope the checkpoint was trained with.
        # These flags only flip requires_grad — they add and remove no modules
        # — so the parameter names are identical either way. They are set
        # anyway, because a gradient smoke test should see the same trainable
        # set the training run did.
        if unfreeze_text_layers > 0:
            for layer in clap.model.text_branch.encoder.layer[
                    -unfreeze_text_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)
            for parameter in clap.model.text_projection.parameters():
                parameter.requires_grad_(True)
        if unfreeze_audio_layers != 0:
            stages = clap.model.audio_branch.layers
            if unfreeze_audio_layers > len(stages):
                raise ValueError(
                    f"unfreeze_audio_layers={unfreeze_audio_layers} exceeds "
                    f"the {len(stages)} HTSAT stages available")
            if unfreeze_audio_layers > 0:
                for stage in stages[-unfreeze_audio_layers:]:
                    for parameter in stage.parameters():
                        parameter.requires_grad_(True)
            for parameter in clap.model.audio_projection.parameters():
                parameter.requires_grad_(True)

        self.unfreeze_text_layers = unfreeze_text_layers
        self.unfreeze_audio_layers = unfreeze_audio_layers
        self.clap = clap.to(device)

    def _resample(self, wav: np.ndarray) -> np.ndarray:
        """44.1 kHz to 48 kHz, through the same resampler the paper used.

        `torchaudio.functional.resample` specifically, not a SciPy equivalent:
        the resampled audio feeds the encoder, so a different filter is a
        different score.
        """
        import torchaudio.functional as AF

        tensor = torch.from_numpy(np.ascontiguousarray(wav)).float().unsqueeze(0)
        return AF.resample(tensor, PIPELINE_SR, CLAP_SR).squeeze(0).numpy()

    @torch.no_grad()
    def encode_audio(self, wavs: list[np.ndarray]) -> torch.Tensor:
        """`(n, 512)` L2-normalized embeddings of float32 mono at 44.1 kHz."""
        resampled = [self._resample(w if w.ndim == 1 else w.mean(axis=-1))
                     for w in wavs]
        embeddings = self.clap.get_audio_embedding_from_data(resampled,
                                                             use_tensor=False)
        tensor = torch.from_numpy(embeddings).float().to(self.device_str)
        return nn.functional.normalize(tensor, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """`(n, 512)` L2-normalized embeddings of text queries."""
        embeddings = self.clap.get_text_embedding(texts, use_tensor=False)
        tensor = torch.from_numpy(embeddings).float().to(self.device_str)
        return nn.functional.normalize(tensor, dim=-1)


class MixJudge(nn.Module):
    """The full model: encoders, role embeddings, and relational fusion.

    Build it from a released checkpoint rather than by hand:

        model = MixJudge.from_checkpoint(mixjudge_ckpt, clap_ckpt)
        scores = model.score(vocal, backing, ["The lead vocal sounds muddy."])
    """

    def __init__(self, clap_checkpoint: str | Path, device: str = "cpu",
                 embed_dim: int = EMBED_DIM,
                 fusion_hidden: int = FUSION_HIDDEN,
                 dropout: float = FUSION_DROPOUT,
                 unfreeze_text_layers: int = 0,
                 unfreeze_audio_layers: int = 0):
        super().__init__()
        self.embed_dim = embed_dim
        self.device_str = device
        self.backbone = CLAPEncoders(
            clap_checkpoint, device=device,
            unfreeze_text_layers=unfreeze_text_layers,
            unfreeze_audio_layers=unfreeze_audio_layers)

        # Declared flat, not inside a `RelationalFusion`, so the parameter
        # names match the released checkpoints exactly — they were saved from a
        # flat model. Holding a `RelationalFusion` as a submodule as well would
        # register every weight twice and make the loader's key-coverage check
        # meaningless. `fuse_state` is the shared implementation.
        self.role_sub = nn.Parameter(torch.zeros(embed_dim))
        self.role_stem = nn.Parameter(torch.zeros(embed_dim))
        self.role_blend = nn.Parameter(torch.zeros(embed_dim))
        self.fusion = FusionMLP(in_dim=5 * embed_dim,
                                hidden_dim=fusion_hidden,
                                out_dim=embed_dim, dropout=dropout)

        # Present for checkpoint compatibility, never read. See the module
        # docstring.
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        self.dim_head = nn.Linear(embed_dim, 12)
        self.severity_head = nn.Linear(embed_dim, 1)

        self.to(device)

    # ── construction ────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path,
                        clap_checkpoint: str | Path, device: str = "cpu",
                        verify: bool = True) -> "MixJudge":
        """Build the architecture the checkpoint describes, and load it.

        The architecture comes from the checkpoint's own record, so a caller
        cannot mismatch them. Raises if any fusion, role, or adapted-encoder
        weight fails to land.
        """
        info = load_checkpoint(checkpoint, verify=verify)
        model = cls(
            clap_checkpoint, device=device,
            embed_dim=info.embed_dim,
            fusion_hidden=info.fusion_hidden,
            dropout=float(info.args.get("dropout") or FUSION_DROPOUT),
            unfreeze_text_layers=info.unfreeze_text_layers,
            unfreeze_audio_layers=info.unfreeze_audio_layers,
        )
        missing, unexpected = model.load_state_dict(info.state_dict,
                                                    strict=False)
        report_load(list(missing), list(unexpected))
        model.eval()
        model.checkpoint_info = info
        return model

    # ── encoding ────────────────────────────────────────────────────────────

    def fuse(self, backing: torch.Tensor, vocal: torch.Tensor,
             blend: torch.Tensor) -> torch.Tensor:
        """Equation 1, over precomputed slot embeddings.

        Slot order is `(backing, vocal, blend)`.
        """
        validate_slots(backing, vocal, blend, self.embed_dim)
        return fuse_state(backing, vocal, blend, self.role_sub, self.role_stem,
                          self.role_blend, self.fusion)

    @torch.no_grad()
    def embed_state(self, vocal: np.ndarray,
                    backing: np.ndarray) -> torch.Tensor:
        """`z_A` for one state: `(512,)`, unit norm.

        The blend is constructed here rather than taken as an argument, so a
        caller cannot accidentally supply a differently-mixed blend than the
        one the model was trained against.
        """
        vocal = np.asarray(vocal, dtype=np.float32).reshape(-1)
        backing = np.asarray(backing, dtype=np.float32).reshape(-1)
        self._validate_audio(vocal, backing)
        blend = make_blend(vocal, backing)
        slots = self.backbone.encode_audio([backing, vocal, blend])
        return self.fuse(slots[0:1], slots[1:2], slots[2:3]).squeeze(0)

    @torch.no_grad()
    def embed_text(self, queries: list[str]) -> torch.Tensor:
        """`(n_queries, 512)` L2-normalized query embeddings."""
        if isinstance(queries, str):
            raise TypeError("pass a list of queries, not a single string")
        if not queries:
            raise ValueError("no queries given")
        return self.backbone.encode_text(list(queries))

    @torch.no_grad()
    def score(self, vocal: np.ndarray, backing: np.ndarray,
              queries: list[str]) -> torch.Tensor:
        """`s(A, q)` for one state against several queries. `(n_queries,)`."""
        state = self.embed_state(vocal, backing)
        return issue_similarity(state.unsqueeze(0),
                                self.embed_text(queries)).squeeze(0)

    @torch.no_grad()
    def score_issues(self, vocal: np.ndarray,
                     backing: np.ndarray) -> dict[str, float]:
        """Similarity to each of the 11 issue anchors, in panel order.

        This is the raw similarity, **not** issue evidence — nothing has been
        subtracted yet. Use `mixjudge.inference.evidence` for the clean-relative
        quantity the paper defines.
        """
        panel = iss.anchor_panel()
        scores = self.score(vocal, backing, [anchor for _, anchor in panel])
        return {issue: float(score)
                for (issue, _), score in zip(panel, scores)}

    def _validate_audio(self, vocal: np.ndarray, backing: np.ndarray) -> None:
        if vocal.size == 0 or backing.size == 0:
            raise ValueError("vocal and backing must both be non-empty")
        if not np.all(np.isfinite(vocal)) or not np.all(np.isfinite(backing)):
            raise ValueError(
                "vocal or backing contains NaN or Inf; the encoder would "
                "return an embedding of NaN without complaining")

    # ── parameter scopes ────────────────────────────────────────────────────

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Every parameter with `requires_grad`, which is the training scope.

        Fusion-only gives the fusion network and role embeddings (plus SigLIP's
        scale and bias, which live outside this module). Adapted additionally
        gives the final HTSAT stage, the final two RoBERTa layers, and their
        projections.
        """
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_scope(self) -> dict[str, int]:
        """Trainable parameter counts by group, for checking the scope."""
        counts: dict[str, int] = {}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("backbone."):
                group = ("adapted text encoder"
                         if "text_branch" in name or "text_projection" in name
                         else "adapted audio encoder")
            elif name.startswith(("fusion.", "role_")):
                group = "fusion and roles"
            else:
                group = "auxiliary (unused at inference)"
            counts[group] = counts.get(group, 0) + parameter.numel()
        return counts


__all__ = [
    "PIPELINE_SR", "CLAP_SR", "BLEND_CEILING_DB",
    "make_blend", "CLAPEncoders", "MixJudge",
]

"""State matching: the pairwise sigmoid loss over audio-caption pairs.

Paper, Section 3.1:

    State-level matching uses a pairwise sigmoid loss L_sig following SigLIP.
    Unlike diagonal-only InfoNCE, it can mark multiple audio-caption pairs as
    positive. Audio state and caption pairs sharing the same recipe and
    nominal severity are positive, including pairs from different clips; all
    other pairs are negative. This dense supervision encourages audio-text
    correspondence for curriculum states while reducing reliance on musical
    content.

The choice of a pairwise sigmoid over a softmax is doing real work. With
diagonal-only InfoNCE, two clips rendered with `muddy_tone` at `medium` would
be negatives of each other — the objective would actively push apart two states
the curriculum considers identical. A sigmoid over independent pairs can mark
both as positive.

`mixjudge.losses.objective` provides the InfoNCE variant too, as the paper's
Table 2 ablation. It is a control, not the submitted objective.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

#: SigLIP's learnable scale, as `log t`. The paper's initialization.
INIT_LOG_SCALE = float(np.log(10.0))

#: SigLIP's learnable bias. Strongly negative at initialization, because most
#: pairs in a batch are negative and the loss should start by predicting that.
INIT_BIAS = -10.0


def state_matching_loss(
    audio_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    targets: torch.Tensor,
    log_scale: torch.Tensor | float = INIT_LOG_SCALE,
    bias: torch.Tensor | float = INIT_BIAS,
) -> torch.Tensor:
    """The pairwise sigmoid loss over every audio-caption pair in a batch.

        L_sig = mean over (i, j) of  -log sigmoid( P_ij * (t * z_i . z_j + b) )

    where `P_ij` is +1 for a positive pair and -1 for a negative one, and
    `t = exp(log_scale)`.

    Args:
        audio_embeddings: `(n, d)` L2-normalized state embeddings.
        text_embeddings: `(n, d)` L2-normalized caption embeddings.
        targets: `(n, n)` of +1 and -1, from
            `mixjudge.curriculum.targets.siglip_targets`.
        log_scale: SigLIP's learnable scale, as a log.
        bias: SigLIP's learnable bias.

    Returns:
        A scalar. The mean is over all `n²` pairs, not only the positives.
    """
    _validate(audio_embeddings, text_embeddings, targets)
    log_scale = torch.as_tensor(log_scale, dtype=audio_embeddings.dtype,
                                device=audio_embeddings.device)
    bias = torch.as_tensor(bias, dtype=audio_embeddings.dtype,
                           device=audio_embeddings.device)

    logits = audio_embeddings @ text_embeddings.T
    return -F.logsigmoid(targets * (logits * log_scale.exp() + bias)).mean()


def infonce_loss(
    audio_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: torch.Tensor | float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE over the batch diagonal — the ablation control.

        L = ( CE(logits / T, arange) + CE(logits.T / T, arange) ) / 2

    Reported in the paper's Table 2 as the `InfoNCE` row. It treats only the
    diagonal as positive, so two clips carrying the same state are negatives of
    each other. The paper's finding is that this performs better than plain
    `L_sig` on most critic-exam measures while transferring *worse* to menu
    selection.

    The temperature is clamped to `[1e-4, 1.0]`, as in the source, so a
    learnable temperature cannot collapse the logits.
    """
    if audio_embeddings.shape != text_embeddings.shape:
        raise ValueError(
            f"audio {tuple(audio_embeddings.shape)} and text "
            f"{tuple(text_embeddings.shape)} must have the same shape")
    if audio_embeddings.ndim != 2 or audio_embeddings.shape[0] == 0:
        raise ValueError("expected a non-empty (n, d) batch")

    temperature = torch.as_tensor(temperature, dtype=audio_embeddings.dtype,
                                  device=audio_embeddings.device)
    temperature = temperature.clamp(min=1e-4, max=1.0)
    logits = (audio_embeddings @ text_embeddings.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)) / 2


def _validate(audio: torch.Tensor, text: torch.Tensor,
              targets: torch.Tensor) -> None:
    if audio.ndim != 2 or text.ndim != 2:
        raise ValueError(
            f"expected (n, d) embeddings, got audio {tuple(audio.shape)} and "
            f"text {tuple(text.shape)}")
    n, d = audio.shape
    if n == 0:
        raise ValueError("cannot compute a state-matching loss on an empty "
                         "batch")
    if text.shape != (n, d):
        raise ValueError(
            f"audio is {(n, d)} but text is {tuple(text.shape)}; both towers "
            f"must produce one embedding per batch element in the same space")
    if targets.shape != (n, n):
        raise ValueError(
            f"targets must be ({n}, {n}) for a batch of {n}, got "
            f"{tuple(targets.shape)}")


__all__ = ["INIT_LOG_SCALE", "INIT_BIAS", "state_matching_loss",
           "infonce_loss"]

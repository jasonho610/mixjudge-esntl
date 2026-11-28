"""MixJudge — a language-queryable critic for vocal mixing.

Reference implementation of the system described in *MixJudge: Learning a
Language-Queryable Critic for Vocal Mixing* (arXiv:2610.30783).

This package is a reference implementation and inference toolkit, not a full
training or dataset release. It lets a reader inspect the vocal-mix
curriculum, generate captions, apply the degradation recipes, build a
same-content training batch, execute the submitted objective, load a released
checkpoint, compute issue evidence, and rank a menu of processing
alternatives.

Four subpackages, each independently usable:

- `mixjudge.curriculum` — the 11 issues plus clean, the caption grammar, the
  18 recipes, and the same-content batch construction.
- `mixjudge.losses` — the submitted objective and each of its four terms.
- `mixjudge.model` — the CLAP encoders, role embeddings, and relational
  fusion network, plus checkpoint loading.
- `mixjudge.inference` — issue evidence and menu selection.

Importing this module pulls in nothing heavy. `mixjudge.curriculum.recipes`
requires pedalboard, which is GPL-3.0; `mixjudge.model` requires the `[model]`
extra. See NOTICE.
"""

from __future__ import annotations

__version__ = "0.1.0"

PAPER_URL = "https://arxiv.org/abs/2610.30783"
PRESENTATION_URL = "https://mixjudge.netlify.app/"
DEMO_URL = "https://mixjudge.netlify.app/demo"

__all__ = ["__version__", "PAPER_URL", "PRESENTATION_URL", "DEMO_URL"]

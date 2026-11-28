"""MixJudge's architecture: CLAP encoders, role embeddings, relational fusion.

`relational_fusion` is importable with torch alone. `mixjudge` and
`checkpoint` additionally need the `[model]` extra, which supplies the CLAP
encoders.
"""

from __future__ import annotations

__all__ = ["relational_fusion", "mixjudge", "checkpoint"]

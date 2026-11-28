"""The vocal-mix curriculum: issues, captions, recipes, and batch structure.

`issues` and `captions` are pure Python and NumPy-free. `recipes` needs
pedalboard (GPL-3.0) and is imported lazily, so a reader who only wants the
vocabulary never pays for the DSP stack.
"""

from __future__ import annotations

__all__ = ["issues", "captions", "recipes", "grouping", "targets"]

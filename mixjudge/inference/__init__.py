"""Issue evidence and menu selection — what the critic is for.

`evidence` implements e_i(A) = s(A, q_i) - s(A, q_0) and the mean and maximum
evidence policies. `menu_selection` renders the fixed 31-candidate menu and
ranks it. `distance` is the acoustic distance used to grade a selection
against a held-out professional version, and is never consulted during
selection itself.
"""

from __future__ import annotations

__all__ = ["evidence", "menu_selection", "distance"]

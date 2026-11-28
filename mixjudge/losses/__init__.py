"""The submitted training objective and each of its four terms.

L = L_sig + .3 L_rank + .1 L_sel + .1 L_opp   (paper Equation 5)

Each term lives in its own module with the paper's equation in its docstring
and the research implementation's arithmetic in its body. Where those two
differ, `objective` documents it rather than silently picking one.
"""

from __future__ import annotations

__all__ = ["state_matching", "ranking", "selectivity", "opposite_issue",
           "objective"]

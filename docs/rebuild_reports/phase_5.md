# Phase 5 — Loss reference implementation

**Gate result: PASS.**

Every individual term and the combined objective match the frozen source values
within 1e-6, the plan's declared tolerance.

## Files added

| path | what it is |
|---|---|
| `mixjudge/losses/state_matching.py` | the pairwise sigmoid loss, plus the InfoNCE control |
| `mixjudge/losses/ranking.py` | severity ordering |
| `mixjudge/losses/selectivity.py` | issue selectivity |
| `mixjudge/losses/opposite_issue.py` | opposite-issue discrimination |
| `mixjudge/losses/objective.py` | the combined objective and its breakdown |
| `docs/MODEL_AND_LOSSES.md` | architecture and objective documentation |
| `tests/equivalence/test_losses.py` | 17 comparisons against the golden |
| `tests/unit/test_losses.py` | 56 hand-worked and contract properties |

## Sources consulted

`scripts/train_structured.py`, the `batch_loss` closure inside `main()` (lines
~1009–1134) together with its nested `siglip_term` and `infonce_term`, the
module-level `SEV_RANK`, `frame()` at line ~831, and the `t_prime`/`bias`
initialization at lines 894–895.

**The losses are not modules in the research implementation.** They are
closures inside `main()`, so there is no importable loss function there and
this phase is a genuine extraction rather than a move. That also means the
golden is the only reference: there was nothing to import and compare against
directly.

## The normalization decision

Phase 0 flagged this and Phase 5 resolves it.

Equations 2, 3, and 4 are printed per constraint with no normalization. The
source divides the ranking term by the squared group size and the selectivity
and opposite-issue terms by the group size, then sums across groups.

**This package reproduces the source arithmetic by default**, because that is
what trained the released checkpoint and what every published number reflects.
Choosing the printed form would have produced a reference implementation whose
numbers no artifact can confirm.

The printed form is available on every term through `normalize=False`, and
`test_unnormalized_form_recovers_the_printed_equations` asserts the exact
factor relating the two — `n²` for ranking, `n` for the margin terms, and
unity for state matching, which has no per-group normalization — **and** that
only the normalized form reproduces the frozen total. So a reader checking the
equations as printed gets exactly that, and nobody can mistake it for the
submitted objective.

Recorded in the contract manifest as
`components.objective.known_deviation_from_paper_notation`, and in
`docs/MODEL_AND_LOSSES.md` under a heading that says so.

Why the source normalizes, which the paper does not say: group size varies with
how many recipes found a clip eligible, which is a property of the audio rather
than of what should be learned from it. Unnormalized, a comparison group of
eight would exert roughly twice the selectivity pressure of a group of four.

## The exact decomposition

The plan requires verifying

```python
total == (w_siglip * state_matching + w_rank * ranking
          + w_selectivity * selectivity + w_opposite * opposite_issue)
```

`ObjectiveBreakdown.check_decomposition()` asserts it, with the weights taken
from `WEIGHTS` — recovered from the canonical arm's own command line
(`--lam-ord 0.3 --lam-sel 0.1 --lam-comp 0.1`), not from memory. Two tests
cover it: one asserting the identity holds, one deliberately corrupting a total
to confirm the check actually fires.

`WEIGHTS` carries the research repository's own disclosure that 0.3/0.1/0.1 are
not test-independent. That disclosure travels with the constant rather than
living only in a report.

## Tests executed

```
$ .venv/bin/python -m pytest -q tests/equivalence/test_losses.py
.................                                                        [100%]

$ .venv/bin/python -m pytest -q tests/unit/test_losses.py
........................................................                 [100%]
```

Against the plan's nine required tests, per loss:

| required | where |
|---|---|
| 1. hand-calculated toy example | `test_state_matching_against_hand_arithmetic`, `test_state_matching_two_by_two_by_hand`, `test_ranking_against_hand_arithmetic`, `test_selectivity_against_hand_arithmetic`, `test_opposite_issue_against_hand_arithmetic` |
| 2. match the source on golden tensors | all of `tests/equivalence/test_losses.py`, including per-pair and per-constraint detail rather than only the sums |
| 3. expected sign and margin direction | `test_ranking_penalizes_the_right_direction`, `test_selectivity_is_exactly_at_the_margin_boundary`, `test_opposite_issue_rises_as_the_wrong_pole_gains`, and the gradient-sign assertions |
| 4. near-zero when satisfied | `test_state_matching_is_near_zero_when_well_separated`, `test_ranking_is_near_zero_when_the_order_is_already_right`, `test_selectivity_against_hand_arithmetic`, `test_opposite_issue_is_zero_when_the_pole_wins_by_the_margin` |
| 5. increased after a violation | `test_state_matching_rises_after_a_deliberate_violation`, `test_ranking_rises_when_the_order_is_violated`, `test_selectivity_rises_after_a_deliberate_violation` |
| 6. finite forward values and gradients | one per loss, plus `test_objective_gradients_reach_every_trainable_input` |
| 7. masking excluded from opposite-issue | `test_masking_is_excluded_from_opposite_issue_supervision`, `test_masking_is_skipped_by_opposite_issue` |
| 8. permutation invariance where expected | `test_state_matching_is_permutation_equivariant`, `test_selectivity_is_invariant_to_reordering_the_degraded_members`, `test_ranking_is_invariant_to_a_constant_offset` |
| 9. empty or invalid input fails clearly | parametrized rejection tests on all four losses and on `full_objective` |

## Three findings

**A float32 round trip, not a divergence.** The golden recorded
`float(t_prime)` where `t_prime` is a default-dtype torch tensor built from
`np.log(10.0)` — so it is the float32 nearest to log 10, 2.3025851249694824,
against this package's float64 constant 2.302585092994046. The parameter the
model actually trains is the float32 value, and both implementations agree
there. The test compares at float32 and says why, rather than loosening a
tolerance until it passes.

**A knife edge at the initialization values.** At `log_scale = log 10` and
`bias = −10`, a cosine of exactly 1.0 gives a logit of `10 × 1 − 10 = 0`, and
flipping a target's sign on a zero logit changes nothing. The
deliberate-violation test initially failed on exactly that. It now sets
`bias=0` and documents why — the knife edge is real, but asserting it is not
what that test is for.

**Orthogonal is not separated.** A "near-zero when satisfied" test failed
because orthogonal embeddings give negative pairs a cosine of 0, which still
costs log 2 each: the loss asks negatives to be *anti-aligned*, not merely
uncorrelated. That is precisely what the −10 bias initialization exists to
shift. Both facts are now asserted — one test builds a genuinely separated
one-dimensional batch, and a companion test pins the orthogonal case at
`2 log 2 / 4` so the first is not read too broadly.

## Unresolved items

None for this phase.

## Deviations from the submitted implementation

**The Rank-N-Contrast loss is omitted.** `scripts/train_structured.py` also
implements `rnc_loss` behind `--lam-rnc`, as a listwise alternative to the
RankNet-style `L_rank`. It is not part of the submitted objective — the
canonical arm runs `--lam-ord 0.3` with no `--lam-rnc` — and shipping it would
invite using it while comparing against Table 1.

**Naming.** `lam_ord` → `ranking`, `lam_sel` → `selectivity`, `lam_comp` →
`opposite_issue`, `t_prime` → `log_scale`. The paper's terms, with the mapping
recorded in the contract manifest.

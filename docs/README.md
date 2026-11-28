# Documentation

| document | what it covers |
|---|---|
| [`CURRICULUM.md`](CURRICULUM.md) | the 11 issues, the caption grammar, the anchors |
| [`RECIPES.md`](RECIPES.md) | the 18 recipes, their gates, the loudness policy |
| [`MODEL_AND_LOSSES.md`](MODEL_AND_LOSSES.md) | the architecture and the objective |
| [`INFERENCE.md`](INFERENCE.md) | issue evidence and menu selection |
| [`LIMITATIONS.md`](LIMITATIONS.md) | what the paper does **not** establish |
| [`rebuild_reports/`](rebuild_reports/) | how this repository was built, phase by phase, including every deviation and unresolved item |

Start with the [README](../README.md). Read
[`LIMITATIONS.md`](LIMITATIONS.md) before quoting any number.

## The rebuild reports

This repository was extracted from a private research implementation in nine
gated phases, each one comparing the public code against outputs frozen from
the original. The reports are the audit trail: what was consulted, what was
tested, what deviates, and what is still unverified.

| phase | gate | subject |
|---|---|---|
| [0](rebuild_reports/phase_0.md) | PASS WITH TODO | evidence inventory and the behavioral contract |
| [1](rebuild_reports/phase_1.md) | PASS | packaging, licensing, CI, compliance |
| [2](rebuild_reports/phase_2.md) | PASS | curriculum vocabulary and captions |
| [3](rebuild_reports/phase_3.md) | PASS | the 18 recipes, bit-exact |
| [4](rebuild_reports/phase_4.md) | PASS | batch construction and target matrices |
| [5](rebuild_reports/phase_5.md) | PASS | the objective |
| [6](rebuild_reports/phase_6.md) | PASS | the model and checkpoint loading |
| [7](rebuild_reports/phase_7.md) | PASS | issue evidence and menu selection |
| [8](rebuild_reports/phase_8.md) | PASS | documentation and the clean-environment audit |
| [9](rebuild_reports/phase_9.md) | — | release candidate and independent review |

`tests/fixtures/contract_manifest.json` is the machine-readable version: every
component mapped to its authoritative source, its paper claim, its golden, and
its tolerance — plus a `declared_gaps` list of what the submitted
implementation does not support and why.

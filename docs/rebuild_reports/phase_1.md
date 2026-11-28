# Phase 1 — Public repository skeleton and compliance

**Gate result: PASS.**

A fresh CPU environment installs the package, imports it from outside the
repository root, and the compliance scan passes.

## Files added

| path | what it is |
|---|---|
| `LICENSE` | MIT, scoped to this repository's code |
| `NOTICE` | every third-party licence, including the GPL-3.0 problem |
| `pyproject.toml` | packaging, direct dependencies, extras, pytest config |
| `CITATION.cff` | citation metadata |
| `README.md` | claim, scope, results, checkpoints, datasets, limitations |
| `mixjudge/__init__.py` + four subpackage `__init__.py` | the package skeleton |
| `mixjudge/py.typed` | type-hint marker |
| `scripts/check_public_repo.py` | the compliance scan |
| `scripts/self_test.sh` | the single test entry point |
| `.github/workflows/ci.yml` | Linux CPU CI on 3.10 and 3.13 |
| `tests/conftest.py` | golden loaders and the version-match helper |
| `tests/unit/test_package.py` | 10 Phase 1 tests |
| `.gitignore` | excludes weights, audio, and arrays by extension |

## The licence decision

**MIT for this repository's code.** The research repository contradicted itself
— `LICENSE` said CC0 (inherited from the LAION-CLAP fork) while
`pyproject.toml` claimed Apache-2.0 — and that contradiction is recorded as an
open item in its own `docs/limitations/threats.md` T9. MIT is the most common
licence for academic reference implementations and resolves the contradiction
in the direction that keeps the authors' attribution, which CC0 would have
given up.

**pedalboard is GPL-3.0, and that is now documented rather than discovered.**
Verified from installed package metadata, not assumed. Every EQ curve, the
limiter, and the reverb in the submitted curriculum are pedalboard calls, so
`mixjudge.curriculum.recipes` cannot run without it. Substituting SciPy
biquads was rejected outright: it would change the rendered audio and
therefore change what the curriculum teaches, which is exactly the
"extract behavior, do not redesign it" rule.

The position taken, and stated in both `NOTICE` and `README.md`: distributing
this repository's source under MIT is unaffected; distributing a **combined
work** that bundles pedalboard puts that artefact under GPL-3.0. The
dependency is confined to one module, and that is called out so a reader who
needs to avoid it knows exactly what they can still use — the curriculum
vocabulary, captions, grouping, targets, losses, model, and inference have no
pedalboard dependency.

`laion-clap` reports CC0-1.0 in its licence field and Apache-2.0 in its
classifiers. `NOTICE` records the contradiction as the upstream's rather than
resolving it unilaterally.

## Dependency policy

Core: numpy, scipy, pedalboard, pyloudnorm, torch, PyYAML, soundfile. Direct
dependencies only — nothing from the research repository's `requirements.txt`
that this package does not import (`torchlibrosa`, `webdataset`, `braceexpand`,
`ftfy`, `h5py`, `gradio`, `scikit-learn`, `pandas`, `wget`, `regex`,
`torchvision`, `transformers`, `librosa`, `tqdm` are all gone).

Two extras, both deliberate:

- `[model]` → `laion-clap`. The CLAP encoders are needed only to load a
  checkpoint and score audio. A reader who wants the curriculum, the losses, or
  the evidence arithmetic should not have to install a 2 GB-checkpoint-loading
  stack.
- `[dereverb]` → `audio-separator`. This is the Phase 0 finding resolved. The
  source's `too_dry_dereverb` calls `audio_separator.Separator` and downloads
  `UVR-DeEcho-DeReverb.pth`, declared in neither of the research repository's
  dependency files. Because the recipe already accepts the dereverbed signal as
  a parameter, the public package makes that the primary interface: the recipe
  is fully usable, testable, and reproducible with no model and no network. The
  extra exists only for callers who want the original end-to-end behaviour.

`requires-python = ">=3.10"`, raised from the research repository's stale
`>=3.7`.

## Tests executed

```
$ .venv/bin/python -m pip install -e ".[dev]"
Successfully installed ... mixjudge-0.1.0 ...

$ .venv/bin/python -c "import mixjudge, sys; print(sys.version.split()[0], mixjudge.__version__)"
3.13.14 0.1.0

$ .venv/bin/python -m pytest -q tests/unit
..........                                                               [100%]

$ .venv/bin/python -m pip check
No broken requirements found.

$ python3 scripts/check_public_repo.py
scanned 30 tracked files
PASS private paths / workspace paths / credentials / forbidden payloads
PASS oversized files / unexpected file types / missing legal files
compliance scan passed
```

Importing from outside the repository is tested the only way that actually
proves it: a subprocess with `cwd="/"`, so the repository directory cannot be
on `sys.path` implicitly.

## Two findings worth recording

**The compliance scan caught a real leak on its first run.** `phase_0.md`
quoted a command line containing the extraction machine's absolute home
directory path, and the Phase 0
commit had included a `__pycache__/*.pyc`. Both are now gone, and
`freeze_goldens.py` was changed to record `"private MixJudge research
repository"` plus the git commit instead of the absolute source path. The
checkpoint reference in the contract manifest was likewise changed from its
GPU-server training-output path to the Hugging Face remote path and
SHA-256, which is both scan-clean and more useful to a reader.

**The test environment floats newer DSP versions than the freeze.** A clean
`pip install -e .` on this machine resolved numpy 2.5.5, scipy 1.18.1, and
pedalboard 0.9.26, against a freeze at 2.4.6 / 1.17.1 / 0.9.23. That is the
cross-version instability Phase 0 declared, arriving immediately. The local
`.venv` is therefore pinned to the freeze versions so the bit-exact hash
comparison genuinely runs, while `tests/conftest.py::dsp_versions_match`
detects a mismatch and makes the suite fall back to acoustic measurements with
an explicit message. CI, on Linux with floating versions, will exercise that
fallback path — which is the honest configuration for a reader.

## Deviations from the plan

**Formatting and lint are configured but narrow.** `[tool.ruff.lint]` selects
only `E4`, `E7`, `E9`, and `F` — real errors, not style. The plan says not to
mechanically rewrite imported scientific code before equivalence is
established, and a line-length or import-order autofix across extracted DSP is
precisely how that equivalence would be lost silently. The config is in place
to be tightened after the equivalence suite is green.

**`README.md` is written in full rather than as a placeholder.** The plan calls
for a placeholder whose commands become executable as components land. The
commands it lists do not all work yet; the file is otherwise accurate and
reviewed. Every command in it is verified verbatim at Phase 8.

**No `assets/` figures yet.** `assets/` exists but is empty; the architecture
and batch-construction figures arrive with Phase 4 and Phase 8.

## Unresolved items

1. The checkpoint archive is still private; `README.md` links it and documents
   the condition plainly rather than implying open access.
2. `CITATION.cff` records the arXiv preprint. It will need the DOI and venue if
   the ICASSP 2027 submission is accepted.

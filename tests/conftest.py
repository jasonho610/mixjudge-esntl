"""Shared fixtures: the goldens, the contract, and the synthetic signals.

`tests/fixtures/signals.py` is imported by path rather than as a package, so
`scripts/freeze_goldens.py` can load exactly the same module when generating
the goldens against the research implementation. One generator, two consumers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures"
GOLDEN = FIXTURES / "golden"

sys.path.insert(0, str(FIXTURES))

import signals as _signals  # noqa: E402


def load_golden(name: str) -> dict:
    """The `golden` payload of one frozen file, without its provenance."""
    return json.loads((GOLDEN / f"{name}.json").read_text())["golden"]


def load_provenance(name: str) -> dict:
    """The environment and source state that produced one golden."""
    return json.loads((GOLDEN / f"{name}.json").read_text())["provenance"]


def dsp_versions_match(name: str) -> tuple[bool, str]:
    """Whether this environment can be held to the golden's sample hashes.

    pedalboard and SciPy are not documented as bit-stable across versions, so a
    hash comparison is only meaningful when the versions agree. When they do
    not, the suite falls back to the acoustic measurements and says so out loud
    rather than quietly weakening the check.
    """
    import numpy
    import pedalboard
    import scipy

    frozen = load_provenance(name)["environment"]
    here = {"numpy": numpy.__version__, "scipy": scipy.__version__,
            "pedalboard": pedalboard.__version__}
    differ = {k: (frozen.get(k), v) for k, v in here.items()
              if frozen.get(k) != v}
    if differ:
        return False, "; ".join(f"{k}: frozen {a} != here {b}"
                                for k, (a, b) in sorted(differ.items()))
    return True, "numpy/scipy/pedalboard match the freeze"


#: Environment variables pointing at the released weights. The model tests
#: skip without them, because the weights are a 2.5 GB download and the rest of
#: the suite is deliberately built to need nothing of the kind.
CLAP_CKPT_ENV = "MIXJUDGE_CLAP_CKPT"
MODEL_CKPT_ENV = "MIXJUDGE_MODEL_CKPT"


def checkpoint_paths() -> tuple[Path, Path] | None:
    """`(clap_backbone, mixjudge_checkpoint)` if both are available."""
    import os
    clap = os.environ.get(CLAP_CKPT_ENV)
    model = os.environ.get(MODEL_CKPT_ENV)
    if not clap or not model:
        return None
    clap, model = Path(clap), Path(model)
    if not clap.is_file() or not model.is_file():
        return None
    return clap, model


@pytest.fixture(scope="session")
def signals():
    return _signals


@pytest.fixture(scope="session")
def checkpoints():
    paths = checkpoint_paths()
    if paths is None:
        pytest.skip(
            f"set {CLAP_CKPT_ENV} and {MODEL_CKPT_ENV} to the released "
            f"checkpoints to run the model tests; see README")
    return paths


@pytest.fixture(scope="session")
def mixjudge_model(checkpoints):
    """The trained model, loaded once for the whole session."""
    from mixjudge.model.mixjudge import MixJudge
    clap, model = checkpoints
    return MixJudge.from_checkpoint(model, clap, device="cpu")


@pytest.fixture(scope="session")
def golden_model() -> dict:
    return load_golden("model")


@pytest.fixture(scope="session")
def golden_selection() -> dict:
    return load_golden("selection")


@pytest.fixture(scope="session")
def contract() -> dict:
    return json.loads((FIXTURES / "contract_manifest.json").read_text())


@pytest.fixture(scope="session")
def golden_curriculum() -> dict:
    return load_golden("curriculum")


@pytest.fixture(scope="session")
def golden_recipes() -> dict:
    return load_golden("recipes")


@pytest.fixture(scope="session")
def golden_grouping() -> dict:
    return load_golden("grouping")


@pytest.fixture(scope="session")
def golden_losses() -> dict:
    return load_golden("losses")


@pytest.fixture(scope="session")
def golden_fusion() -> dict:
    return load_golden("fusion")


@pytest.fixture(scope="session")
def golden_inference() -> dict:
    return load_golden("inference")

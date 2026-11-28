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


@pytest.fixture(scope="session")
def signals():
    return _signals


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

"""Phase 1: the package is installable, importable, and legally labelled."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import mixjudge

ROOT = Path(__file__).resolve().parents[2]


def test_version_is_declared():
    assert mixjudge.__version__
    assert mixjudge.__version__ == "0.1.0"


def test_links_point_where_the_readme_says():
    assert mixjudge.PAPER_URL == "https://arxiv.org/abs/2610.30783"
    assert mixjudge.PRESENTATION_URL == "https://mixjudge.netlify.app/"
    assert mixjudge.DEMO_URL == "https://mixjudge.netlify.app/demo"


def test_imports_from_outside_the_repository():
    """A package that only imports from its own source tree is not installed.

    Run in a subprocess from the filesystem root, so the repository directory
    cannot be on `sys.path` implicitly.
    """
    out = subprocess.run(
        [sys.executable, "-c", "import mixjudge; print(mixjudge.__version__)"],
        cwd="/", capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == mixjudge.__version__


@pytest.mark.parametrize("name", ["curriculum", "losses", "model", "inference"])
def test_subpackages_import(name):
    """Importing a subpackage must not drag in the heavy or optional stack."""
    __import__(f"mixjudge.{name}")


def test_legal_files_present_and_substantive():
    for name, floor in (("LICENSE", 1000), ("NOTICE", 2000),
                        ("CITATION.cff", 500), ("README.md", 4000)):
        path = ROOT / name
        assert path.is_file(), f"{name} missing"
        assert path.stat().st_size > floor, f"{name} is suspiciously short"


def test_licence_is_mit_and_scoped():
    text = (ROOT / "LICENSE").read_text()
    assert "MIT License" in text
    # The scope note matters: the weights and corpora are not MIT.
    assert "does not cover the" in text


def test_notice_records_the_gpl_dependency():
    """pedalboard being GPL-3.0 is the one licence fact a reader must not miss."""
    text = (ROOT / "NOTICE").read_text()
    assert "GPL-3.0" in text
    assert "pedalboard" in text
    assert "laion" in text.lower()
    for corpus in ("MoisesDB", "MUSDB18-HQ", "MedleyDB"):
        assert corpus in text, f"{corpus} not attributed in NOTICE"

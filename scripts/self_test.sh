#!/usr/bin/env bash
# The single entry point. CI runs exactly this; so should you.
#
# Stops at the first failure and exits non-zero. Stages are ordered cheapest
# first, so a syntax error surfaces before the audio rendering does.
set -euo pipefail

cd "$(dirname "$0")/.."

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "dependency consistency"
python -m pip check

step "compile"
python -m compileall -q mixjudge examples scripts tests

step "package imports from outside the repo"
(cd / && python -c "import mixjudge; print('mixjudge', mixjudge.__version__)")

step "unit tests"
pytest -q tests/unit

step "equivalence against the research implementation"
pytest -q tests/equivalence

step "integration tests"
pytest -q tests/integration

step "examples (smoke)"
python examples/generate_caption.py --smoke
python examples/apply_recipe.py --smoke
python examples/inspect_batch.py --smoke
python examples/score_issues.py --smoke
python examples/select_candidate.py --smoke

step "behavioral contract"
python scripts/build_contract_manifest.py --check
python scripts/check_contract.py

step "public-repository compliance"
python scripts/check_public_repo.py

printf '\n\033[1;32mall stages passed\033[0m\n'

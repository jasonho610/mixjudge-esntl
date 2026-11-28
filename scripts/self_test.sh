#!/usr/bin/env bash
# The single entry point. CI runs exactly this; so should you.
#
# Stops at the first failure and exits non-zero. Stages are ordered cheapest
# first, so a syntax error surfaces before the audio rendering does.
#
# Set PYTHON to choose the interpreter; it defaults to `python`, which is right
# inside an activated virtualenv and in CI. Pointing it at the wrong
# interpreter is the one mistake worth guarding against — `pip check` would
# audit some unrelated environment and fail for reasons that have nothing to do
# with this package — so the interpreter in use is printed up front and
# verified to have mixjudge installed before anything else runs.
#
#   ./scripts/self_test.sh
#   PYTHON=.venv/bin/python ./scripts/self_test.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# Resolved to an absolute path, because one stage runs from the filesystem
# root to prove the package imports from outside the repository, and a relative
# interpreter path would not survive that.
PYTHON="$("${PYTHON:-python}" -c 'import sys; print(sys.executable)')"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "interpreter"
"$PYTHON" -c 'import sys; print(sys.executable); print("python", sys.version.split()[0])'
if ! "$PYTHON" -c 'import mixjudge' 2>/dev/null; then
  printf '\033[1;31mmixjudge is not importable by %s\033[0m\n' "$PYTHON" >&2
  printf 'Install it first (pip install -e ".[dev]"), or set PYTHON to the\n' >&2
  printf 'interpreter that has it — e.g. PYTHON=.venv/bin/python\n' >&2
  exit 1
fi
"$PYTHON" -c 'import mixjudge; print("mixjudge", mixjudge.__version__, "from", mixjudge.__file__)'

step "dependency consistency"
"$PYTHON" -m pip check

step "compile"
"$PYTHON" -m compileall -q mixjudge examples scripts tests

step "package imports from outside the repo"
(cd / && "$PYTHON" -c "import mixjudge; print('mixjudge', mixjudge.__version__)")

step "unit tests"
"$PYTHON" -m pytest -q tests/unit

step "equivalence against the research implementation"
"$PYTHON" -m pytest -q tests/equivalence

step "integration tests"
"$PYTHON" -m pytest -q tests/integration

step "examples (smoke)"
"$PYTHON" examples/generate_caption.py --smoke
"$PYTHON" examples/apply_recipe.py --smoke
"$PYTHON" examples/inspect_batch.py --smoke
"$PYTHON" examples/score_issues.py --smoke
"$PYTHON" examples/select_candidate.py --smoke

step "generated files are current"
"$PYTHON" scripts/build_curriculum_config.py --check
"$PYTHON" scripts/build_contract_manifest.py --check
"$PYTHON" scripts/build_release_manifest.py --check

step "behavioral contract"
"$PYTHON" scripts/check_contract.py

step "public-repository compliance"
"$PYTHON" scripts/check_public_repo.py

printf '\n\033[1;32mall stages passed\033[0m\n'

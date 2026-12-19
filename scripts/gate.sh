#!/usr/bin/env bash
# The checks a change must pass before it is committed; CI runs the same script.
# Usage: scripts/gate.sh [--sim]   (--sim also runs the simulator tests; needs `uv sync --extra sim`)
set -euo pipefail
cd "$(dirname "$0")/.."

# A pass only means something for the code it ran on: fail if HEAD or any file changes mid-run
# (a branch switched under a long sim run once made its pass describe neither branch).
stamp() {  # HEAD, the changed files, and what changed in them; empty outside a git checkout
  git rev-parse HEAD 2>/dev/null || true
  git status --porcelain 2>/dev/null || true
  { git diff HEAD 2>/dev/null || true; } | git hash-object --stdin 2>/dev/null || true
  # files not added yet: their contents too, since `git diff HEAD` leaves them out
  git ls-files -o --exclude-standard -z 2>/dev/null | xargs -0 git hash-object -- 2>/dev/null || true
}
before=$(stamp)

echo "== lint";   uv run ruff check src tests scripts
echo "== format"; uv run ruff format --check src tests scripts
echo "== tests";  RELIA_SIM_TESTS= uv run pytest -q
if [ "${1:-}" = "--sim" ]; then
  echo "== sim tests"; RELIA_SIM_TESTS=1 uv run pytest -v --durations=0 tests/test_so101_sim.py tests/test_sim_integration.py
fi
if [ "$(stamp)" != "$before" ]; then
  echo "gate: the checkout changed while the gate ran (HEAD or files); rerun it on one version" >&2
  exit 1
fi
echo "gate: all checks passed"

#!/usr/bin/env bash
# What CI runs, on this machine, at no cost: a fresh clone of the committed HEAD, in a clean Linux
# container with only the core install, runs the gate, the Action's self-test and the PR title
# check; --sim adds the sim gate (software rendering, as on the runners). The merge bar when GitHub
# Actions can't run. Needs Docker.
# Not the same as GitHub: on this Mac the container is Linux on arm64 (runners are x86_64), and the
# self-test runs scripts/action_gate.sh directly, so action.yml's own wiring (setup-python, the
# inputs-to-env mapping) is checked only by GitHub CI; say so on a PR that changes action.yml.
# Usage: scripts/local-ci.sh [--sim] [--title "feat: ..."]   (title defaults to HEAD's subject)
# Exit: 0 all passed, 1 a check failed, 2 bad usage or a dirty checkout.
set -euo pipefail
# All in one function, called and exited on one line: bash parses that whole before running it, so
# editing this file during a long --sim run can't change the steps that run next.
main() {
  cd "$(dirname "$0")/.."

  sim=0 title=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --sim) sim=1 ;;
      --title) title="${2:?--title needs a value}"; shift ;;
      *) echo "usage: scripts/local-ci.sh [--sim] [--title TITLE]" >&2; exit 2 ;;
    esac
    shift
  done

  # Only committed code is checked, so a pass describes a commit and nothing else.
  if [ -n "$(git status --porcelain)" ]; then
    echo "local-ci: uncommitted changes; commit them first (the check runs on a clone of HEAD)" >&2
    exit 2
  fi
  [ -n "$title" ] || title=$(git log -1 --format=%s)

  # Same rule as .github/workflows/pr-title.yml.
  re='^(feat|fix|docs|style|refactor|perf|test|chore|ci|build|revert)(\([a-z0-9-]+\))?: [a-z0-9].*[^.]$'
  if [[ ! "$title" =~ $re ]] || [ ${#title} -gt 72 ]; then
    echo "local-ci: title must look like 'feat: add walk alignment' (<= 72 chars, no period): $title" >&2
    exit 1
  fi

  docker=${DOCKER:-docker}  # tests point this at a missing binary
  command -v "$docker" >/dev/null || { echo "local-ci: needs docker" >&2; exit 2; }

  sha=$(git rev-parse HEAD)
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  git clone -q --no-hardlinks . "$work/repo"
  git -C "$work/repo" checkout -q --detach "$sha"

  image=python:3.12-bookworm
  uv_version=0.13.7
  # Caches live in named volumes, as actions/cache keeps them on the runner; never the Mac's caches.
  run() {
    "$docker" run --rm -v "$work/repo:/repo" -w /repo \
      -v relia-ci-uv:/root/.cache/uv -v relia-ci-assets:/root/.cache/relia \
      -v relia-ci-hf:/root/.cache/huggingface \
      -e UV_LINK_MODE=copy -e PIP_DISABLE_PIP_VERSION_CHECK=1 "$image" bash -euo pipefail -c "
        git config --global --add safe.directory /repo
        pip install --quiet --root-user-action=ignore uv==$uv_version
        $1"
  }

  echo "== local-ci $sha: core gate (Linux, core install only)"
  run 'uv sync --python 3.12 && scripts/gate.sh'

  echo "== local-ci: the Action's self-test"
  run '
    python -m venv /tmp/action && . /tmp/action/bin/activate
    python -m pip install --quiet . && python scripts/example_rows.py /tmp/rows
    out=$(mktemp); export GITHUB_STEP_SUMMARY=$(mktemp)
    case_() {  # name expected-verdict expected-exit main candidate
      : > "$out"
      set +e; GITHUB_OUTPUT=$out MAIN=$3 CANDIDATE=$4 bash scripts/action_gate.sh >/dev/null; code=$?; set -e
      got=$(sed -n "s/^verdict=//p" "$out")
      if [ "$got" != "$1" ] || [ "$code" != "$2" ]; then
        echo "self-test: expected $1 (exit $2), got ${got:-nothing} (exit $code) for $3 vs $4" >&2; exit 1
      fi
      echo "self-test: $1 ok"
    }
    case_ pass 0 /tmp/rows/main /tmp/rows/same
    case_ regressed 1 /tmp/rows/main /tmp/rows/worse
    case_ pass 0 "/tmp/rows/main
  /tmp/rows/cells/*/main" "/tmp/rows/same
  /tmp/rows/cells/*/same"
    case_ error 2 /tmp/rows/main /tmp/rows/no_such_run'

  if [ "$sim" = 1 ]; then
    echo "== local-ci: sim gate (OSMesa software rendering, as on the runners)"
    run '
      apt-get update -q >/dev/null && apt-get install -yq libosmesa6 ffmpeg >/dev/null
      export MUJOCO_GL=osmesa UV_NO_SYNC=1
      uv sync --python 3.12 --extra sim
      uv pip uninstall triton  # segfaults after OSMesa loads; see .github/workflows/sim.yml
      scripts/gate.sh --sim'
  fi
  echo "local-ci: all checks passed on $sha"
}
main "$@"; exit

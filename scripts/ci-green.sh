#!/usr/bin/env bash
# Wait for a PR's checks to finish, then exit 0 only if every check passed or was skipped.
# Polls the final states itself: `gh pr checks --watch` can return while checks are still
# registering, and can exit 0 with a failed check.
# Usage: scripts/ci-green.sh <pr-number> [max-minutes, default 60]
set -uo pipefail
pr=${1:?usage: scripts/ci-green.sh <pr-number> [max-minutes]}
deadline=$(($(date +%s) + ${2:-60} * 60))
sleep 20  # checks take a few seconds to register after a push
while :; do
  states=$(gh pr checks "$pr" --json name,bucket --jq '.[] | "\(.bucket) \(.name)"' 2>/dev/null)
  if [ -n "$states" ] && ! grep -q '^pending ' <<<"$states"; then
    break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "$states"
    echo "ci-green: still pending after ${2:-60} minutes" >&2
    exit 1
  fi
  sleep 30
done
echo "$states"
if grep -qv '^\(pass\|skipping\) ' <<<"$states"; then
  echo "ci-green: not green" >&2
  exit 1
fi
echo "ci-green: all checks passed"

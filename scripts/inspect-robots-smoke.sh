#!/usr/bin/env bash
# relia as an inspect-robots analyzer, against inspect-robots as released: run in CI (ci.yml),
# and locally with relia and inspect-robots installed in the active environment.
# 1. `inspect-robots list` finds the relia analyzer through its entry point.
# 2. Two real logs from inspect-robots' own cubepick sim (numpy only, a few seconds): a scripted
#    and a random policy on the same task and seed.
# 3. `inspect-robots analyze relia` on both exits 0, writes the reliability card and prints the
#    head-to-head.
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home"  # no user config.ini changes what runs; nothing is written to the real one
mkdir -p "$HOME"

inspect-robots --version
inspect-robots list | grep -qx '  - relia' || {
  echo "inspect-robots does not list the relia analyzer" >&2
  inspect-robots list >&2
  exit 1
}

for policy in scripted random; do
  inspect-robots run --task cubepick-reach --embodiment cubepick --policy "$policy" \
    --grader none --no-prompt --no-live-log --no-store-frames --no-rerun \
    --epochs 5 --seed 0 --log-dir "$work/logs/$policy" > /dev/null
done
logs=("$work"/logs/scripted/*.json "$work"/logs/random/*.json)
[ "${#logs[@]}" -eq 2 ] && [ -f "${logs[0]}" ] && [ -f "${logs[1]}" ] || {
  echo "expected one log per policy, got: ${logs[*]}" >&2
  exit 1
}

inspect-robots analyze relia "${logs[@]}" --out "$work/cards" | tee "$work/analysis.txt"
[ -s "$work/cards/reliability-card.md" ] || {
  echo "no reliability-card.md in --out" >&2
  ls -la "$work/cards" >&2 || true
  exit 1
}
grep -q "95%" "$work/analysis.txt" || { echo "no 95% interval in the analysis" >&2; exit 1; }
echo "inspect-robots smoke: relia found, analyzed two real logs, wrote reliability-card.md"

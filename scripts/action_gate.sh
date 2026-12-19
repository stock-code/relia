#!/usr/bin/env bash
# The gate step of action.yml. MAIN and CANDIDATE each hold one path, or one per line (globs
# allowed) for a run stored as one relia pick folder per stress cell. Writes the verdict to
# GITHUB_OUTPUT: pass (exit 0), regressed (exit 1), or error (anything else: bad input).
set -o pipefail  # bash 3 too (macOS): no mapfile, no -u with empty arrays

expand() {  # one path or glob per line -> one path per line; an unmatched glob stays as typed
  local IFS=$'\n' line
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [ -n "$line" ] || continue
    # shellcheck disable=SC2206  # unquoted on purpose: expand the glob, split only on newlines
    local hits=($line)
    printf '%s\n' "${hits[@]}"
  done <<< "$1"
}

main=() cand=()
while IFS= read -r p; do main+=("$p"); done < <(expand "${MAIN:-}")
while IFS= read -r p; do cand+=("$p"); done < <(expand "${CANDIDATE:-}")
if [ "${#main[@]}" -eq 1 ] && [ "${#cand[@]}" -eq 1 ]; then
  args=("${main[0]}" "${cand[0]}")
else
  args=(--main "${main[@]}" --candidate "${cand[@]}")
fi

log=$(mktemp)  # not in the checkout: the consumer's files stay as they are
relia gate "${args[@]}" --alpha "${ALPHA:-0.05}" 2>&1 | tee "$log"
code=${PIPESTATUS[0]}
{ echo "### relia gate"; echo '```'; cat "$log"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
rm -f "$log"
case "$code" in
  0) echo "verdict=pass" >> "$GITHUB_OUTPUT" ;;
  1) echo "verdict=regressed" >> "$GITHUB_OUTPUT" ;;
  *) echo "verdict=error" >> "$GITHUB_OUTPUT" ;;
esac
exit "$code"

#!/usr/bin/env bash
# The gate step of action.yml. MAIN and CANDIDATE each hold one path, or one per line (globs
# allowed) for a run stored as one relia pick folder per stress cell. Writes the verdict to
# GITHUB_OUTPUT: pass (exit 0), regressed (exit 1), or error (anything else: bad input), and
# `markdown`: the verdict and, for pass or regressed, a table of both runs' rates with 95%
# intervals (relia report --markdown); the same goes to GITHUB_STEP_SUMMARY when it is set.
# METRIC is success (default) or score: gate on mean partial credit in [0, 1].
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

card() {  # a side's relia report card under a heading; a failure is said, not fatal
  local title=$1
  shift
  echo
  echo "#### $title"
  echo
  relia report "$@" --combine --markdown --metric "$metric" 2> /dev/null \
    || echo "(relia report could not build this table; the verdict above stands)"
}

metric=${METRIC:-success}
log=$(mktemp) md=$(mktemp)  # not in the checkout: the consumer's files stay as they are
case "$metric" in
  success | score)
    relia gate "${args[@]}" --alpha "${ALPHA:-0.05}" --metric "$metric" 2>&1 | tee "$log"
    code=${PIPESTATUS[0]}
    ;;
  *)
    echo "relia: the metric input is success or score, got '$metric'" | tee "$log"
    code=2
    ;;
esac
case "$code" in
  0) verdict=pass ;;
  1) verdict=regressed ;;
  *) verdict=error ;;
esac
{
  echo "### relia gate: $verdict"
  echo
  echo '```'
  cat "$log"
  echo '```'
  if [ "$code" -le 1 ]; then  # a verdict: add both runs' rates with 95% intervals
    if [ "$metric" = score ]; then
      echo
      echo "The verdict above and the tables below compare mean scores in [0, 1]."
    fi
    # one card per side: CI's two runs often share a name, and --combine (one relia pick
    # folder per stress cell reads as one run) would merge or refuse them in one report
    card "Current" "${main[@]}"
    card "Candidate" "${cand[@]}"
  fi
} > "$md"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$md" >> "$GITHUB_STEP_SUMMARY"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  delim="RELIA_MD_$RANDOM$RANDOM"  # a heredoc output: the table spans lines
  { echo "verdict=$verdict"; echo "markdown<<$delim"; cat "$md"; echo "$delim"; } >> "$GITHUB_OUTPUT"
fi
rm -f "$log" "$md"
exit "$code"

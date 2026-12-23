#!/usr/bin/env bash
# The step of actions/audit-datasets/action.yml. DATASETS holds one dataset per line: a local
# folder, a norm_stats.json, a Hugging Face Hub id or a huggingface.co/datasets link (globs allowed
# for local paths). Runs relia check-demos on all of them with --stats-only --markdown and keeps
# its exit code: clean (0), findings (1), or error (anything else: bad or unreadable input, never
# reported as clean). Writes verdict and markdown (the card, or the error) to GITHUB_OUTPUT; the
# same markdown goes to GITHUB_STEP_SUMMARY when it is set.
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

ds=()
while IFS= read -r p; do ds+=("$p"); done < <(expand "${DATASETS:-}")
card=$(mktemp) err=$(mktemp) md=$(mktemp)  # not in the checkout: the consumer's files stay
if [ "${#ds[@]}" -eq 0 ]; then
  echo "relia: the datasets input is empty: give one dataset per line" > "$err"
  code=2
else
  relia check-demos "${ds[@]}" --stats-only --markdown > "$card" 2> "$err"
  code=$?
fi
case "$code" in
  0) verdict=clean ;;
  1) verdict=findings ;;
  *) verdict=error ;;
esac
if [ "$code" -le 1 ]; then
  cat "$card" > "$md"
else  # an error is shown as one, never as a card
  { echo "### relia check-demos: error"; echo; echo '```'; cat "$err"; echo '```'; } > "$md"
fi
cat "$md"
cat "$err" >&2
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$md" >> "$GITHUB_STEP_SUMMARY"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  delim="RELIA_MD_$RANDOM$RANDOM"  # a heredoc output: the card spans lines
  { echo "verdict=$verdict"; echo "markdown<<$delim"; cat "$md"; echo "$delim"; } >> "$GITHUB_OUTPUT"
fi
rm -f "$card" "$err" "$md"
exit "$code"

#!/usr/bin/env bash
# The step of actions/check-eval/action.yml. COMMAND is one lerobot-eval command line (it is read,
# never run); it may span lines, with or without a backslash at each end. STRICT is true (default:
# a trap fails the step) or false (a trap only warns). Runs relia check-eval --markdown and writes
# verdict to GITHUB_OUTPUT: pass (exit 0), traps (exit 1, or 0 when STRICT is false), or error
# (exit 2: anything relia could not check, never reported as a pass), and markdown (the card, or
# the error); the same markdown goes to GITHUB_STEP_SUMMARY when it is set.
set -o pipefail  # bash 3 too (macOS)

command=${COMMAND:-}
command=${command//$'\r'/}
# comments are not flags: a whole line, or the end of one unless a quote follows the #
command=$(sed -E -e "s/^[[:blank:]]*#.*//" -e "s/[[:blank:]]#[^\"']*\$//" <<< "$command")
command=${command//\\$'\n'/ }  # a line continuation, as the shell reads it
# a folded YAML block (>-) makes it backslash-space, which would glue the next flag to a space
command=$(sed -E -e 's/(^|[[:space:]])\\([[:blank:]]|$)/\1 /g' -e 's/\\[[:blank:]]+--/ --/g' \
  <<< "$command")
strict=${STRICT:-true}
# check-eval keeps the last value of a repeated flag, so a second command would hide the first
# (the flag may be quoted: "--policy.path=x")
q="[\"']?"
policies=$(grep -oE "(^|[[:space:]])$q--(policy\.path|model\.repo_or_path)$q([=[:space:]]|\$)" \
  <<< "$command" | wc -l)

card=$(mktemp) err=$(mktemp) md=$(mktemp)  # not in the checkout: the consumer's files stay
code=2
if [ -z "${command//[[:space:]]/}" ]; then
  echo "relia: the command input is empty: give the lerobot-eval command to check" > "$err"
elif [ "$strict" != true ] && [ "$strict" != false ]; then
  echo "relia: the strict input is true or false, got '$strict'" > "$err"
elif [ "$policies" -gt 1 ]; then
  echo "relia: the command input names $((policies)) policies: give one command per step" > "$err"
else
  args=(--markdown)
  [ "$strict" = true ] && args+=(--strict)
  relia check-eval "${args[@]}" -- "$command" > "$card" 2> "$err"
  code=$?
  # python exits 1 too when relia can't start: without a card there is no verdict
  grep -q '^### relia check-eval: ' "$card" || code=2
fi
if [ "$code" -gt 1 ]; then
  verdict=error
  { echo "### relia check-eval: error"; echo; echo '```'; cat "$err"; echo '```'; } > "$md"
else
  verdict=traps
  grep -q '^### relia check-eval: PASS$' "$card" && verdict=pass
  cat "$card" > "$md"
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

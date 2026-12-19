# relia — notes for Claude

Reliability harness for robot policies: LeRobot policy + sim task → many perturbed rollouts →
success with confidence intervals, paired comparisons, trials needed, failure taxonomy (rules +
human review) → report. Also judges `lerobot-eval` output and inspect-robots logs.
Decisions: `docs/adr/`. Results: `docs/findings.md`.

Layout of `src/relia/`: `cli.py` (commands only) plus five folders. `core/` (stats, taxonomy,
rows, reports; numpy only, imports no other folder), `checks/` (pre-run checks: eval commands,
policy inputs, calibration, camera, demos; never imports `robot/` or `races/`), `sim/`
(simulated SO-101, perturbations, rollouts), `robot/` (lerobot driver, checkpoint loading),
`races/` (paired races, real-arm sessions, pick, verify). `tests/test_layout.py` enforces the
import rules. Old flat paths (`relia.stats`) still import via `relia._MOVED`; a new module goes
in a folder and in that map.

## Commands
- Setup (core, what CI runs): `uv sync`
- Setup with simulators (heavy; CI uses it only in the sim job): `uv sync --extra sim`
- Done means `scripts/gate.sh` passes (lint, format check, tests; CI runs the same script)
- CI on this machine, at no cost: `scripts/local-ci.sh [--sim]` (Docker; a clone of HEAD in Linux)
- Touching the simulators, the robot driver or demos: `scripts/gate.sh --sim`, and on the PR
  `scripts/local-ci.sh --sim` (GitHub runs the sim job only weekly and by hand, to stay free),
  and `relia verify <stored so101-sim rows> --batches 10` on a trained checkpoint (weights are
  local, so CI can't): it must say "Reproduced".

## How a change lands
1. **One change, one branch.** Branch from an up-to-date `main` as `<type>/<short-name>`. Never
   commit on `main`. A change does one thing.
2. **Test first** for any finding from real runs (it must fail without the fix).
3. **Gate before every commit:** `scripts/gate.sh`. Conventional Commits, checked by
   `.githooks/commit-msg` (enable once per clone: `git config core.hooksPath .githooks`).
   One or two commits per branch.
4. **Open a PR** with `gh pr create`, body from `.github/pull_request_template.md`.
5. **Merge when CI is green** (`scripts/ci-green.sh <pr>` exits 0) and, for a change to `src/`,
   the sim tests, `scripts/gate.sh` or deps, `scripts/local-ci.sh --sim` passed on the PR merged
   onto the latest `main`; then `gh pr merge --squash --delete-branch`. When GitHub Actions can't
   run (Actions minutes are billed while the repo isn't public), `scripts/local-ci.sh --title
   "<PR title>"` on that merge stands in for CI green. The PR says which checks it met.
6. **Never in a commit:** rollout outputs, clips, model weights, personal paths.

## Honesty rules (the product)
- Every rate is shown with its sample size and a confidence interval.
- Report what was not checked. A policy matching its published number is a result too.
- Core (stats, taxonomy, report) must import without torch or simulators; tests use synthetic traces.

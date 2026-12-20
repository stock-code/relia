# ADR-007: Simulator tests on every pull request

*Date: 2026-12-19 · Status: accepted · Supersedes decision 2 of [ADR-006](006-ci-within-the-free-allowance.md)*

## Context
ADR-006 moved the `sim` job (10 to 15 minutes of software-rendered simulation) off pull requests
because the repository was private and hosted minutes were billed. It said per-PR sim runs could
come back once the repository was public. It has been public since 18 December 2026, and GitHub's
standard hosted runners are free for public repositories.

Meanwhile the per-PR sim check ran only on the maintainer's machine (`scripts/local-ci.sh --sim`):
an arm64 Linux container, while GitHub's runners are x86_64. An x86-only regression surfaced only
in the weekly run, days late, and an outside contributor's PR had no sim check at all.

## Decision
1. **`sim` runs on every pull request and on `main` after a merge,** plus weekly (new upstream
   releases with no code change) and by hand.
2. **PRs that change only Markdown or `docs/` skip it.** No narrower path filter: ADR-006 found
   the sim tests import the whole package, so any code change can break them.
3. **Runs are grouped per PR.** A newer push cancels that PR's stale run; runs on other PRs, on
   `main` and the weekly run are never cancelled.
4. **`sim-tests` is part of CI green** for PRs that change code. `scripts/local-ci.sh --sim` stays
   as the check to run before pushing, and as the merge bar if GitHub can't run jobs.
5. Tests pin the triggers and the per-PR grouping.

## Consequences
- Each code PR waits 10 to 15 more minutes for CI. `ci-green.sh` already waits for every check.
- Free only while the repository is public and on standard runners. Going private again, or
  moving to larger runners, means revisiting this.
- `sim-tests` is not a required status check yet, so a red run does not block the merge button;
  the merge rule in CLAUDE.md does.

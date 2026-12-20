# ADR-006: CI within GitHub's free allowance

*Date: 2026-11-28 · Status: accepted; decision 2 superseded by [ADR-007](007-simulator-tests-on-every-pr.md)*

## Context
The repository is private, so GitHub-hosted runs use a monthly allowance of minutes and then cost
money. From 15 to 28 November CI used about 2,059 job-minutes in 559 runs, and on 28 November
GitHub stopped starting jobs. Two causes: `ci` ran twice per pull request (186 of its 488 runs
were branch pushes that a pull-request run repeated), and the `sim` job, 10 to 15 minutes of
software-rendered simulation, ran on every pull request and used 55% of the minutes (71 runs).
A path filter would not have helped: it would have skipped 1 of those 71 runs, since the sim
tests import the whole package through the CLI.

## Decision
1. **`ci` runs on pull requests and on `main`,** not on branch pushes. A newer push cancels a
   stale pull-request run, and every job has a timeout.
2. **The `sim` job runs on GitHub weekly on `main` and by hand,** not per pull request.
3. **`scripts/local-ci.sh` runs CI's checks on this machine for free:** a clone of the committed
   HEAD, in a clean Linux container with only the core install, runs the gate, the Action's
   self-test and the title rule; `--sim` adds the sim job's steps (OSMesa rendering). It is the
   per-PR sim check, and the whole merge bar while GitHub can't run jobs.
4. Tests pin the triggers (the sim job never runs per PR or push) and the shared title rule.

## Consequences
- At November's pace `ci` would use about 1,200 of the 2,000 minutes a month (921 minutes in two
  weeks, less the 186 repeated runs), and the weekly sim run adds about an hour. A faster pace can
  still run out; a $0 spending limit makes GitHub stop jobs instead of charging.
- What local runs don't match: the container is arm64 Linux on this Mac (runners are x86_64), and
  the self-test calls `scripts/action_gate.sh` directly, so `action.yml`'s own wiring is checked
  only by GitHub CI. A regression specific to x86 would surface in the weekly sim run, days late.
- Once the repository is public, hosted minutes are free and per-PR sim runs can come back.

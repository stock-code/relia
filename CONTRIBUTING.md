# Contributing to relia

relia's product is an honest number, so a change is judged first on whether its numbers are
right and say how sure they are.

## Set up

```bash
uv sync                # the core: stats, taxonomy, store, report, gate
uv sync --extra sim    # optional: torch, lerobot and the simulators
git config core.hooksPath .githooks   # commit-message check
```

## Before you open a pull request

- `scripts/gate.sh` passes: lint, format and the tests, as CI runs them.
- Touching the simulators, the robot driver or demos: `scripts/gate.sh --sim` too.
- `scripts/local-ci.sh` runs CI in a clean Linux container on your machine (Docker);
  `scripts/local-ci.sh --sim` adds the simulator tests.
- One change per branch and pull request, in one or two commits. Commit subjects follow
  Conventional Commits: `fix: ...`, `feat(report): ...`, lowercase, at most 72 characters.
- Fill in the pull request template, including what you did not check.

## Rules the code keeps

- **Core stays light.** `relia.stats`, `taxonomy`, `store`, `report`, `gate` and `verify` import
  without torch, lerobot or a simulator. Tests that need an extra use `pytest.importorskip`.
- **Test first for bugs.** Add a test that fails without the fix, and quote its failure in the
  pull request.
- **Every rate carries its sample size and a 95% interval** (`k/n`, Wilson), in output, docs and
  findings. Say what was not checked.
- **Exit codes mean something.** In new and changed commands, exit 1 is a measured result (a
  regression, an alarm, a trap) and bad input is exit 2 with a `relia:` message, never 1. A few
  older commands still exit 1 on bad input; `skills/relia/SKILL.md` lists which keep the rule.
- **No rollout outputs, clips, model weights or personal paths** in commits.

## Proposing a benchmark or robot adapter

Open a feature request first with: the task and how success is decided, the rows relia would
store (task, seed, success, and what pairs two policies on the same start), a small sample file,
and how you'd check relia's numbers against the benchmark's own (`relia verify` on stored rows
should say "Reproduced"). An adapter lands with a test on synthetic traces that runs without the
benchmark installed.

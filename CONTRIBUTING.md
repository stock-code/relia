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
- Touching `core/inspect_plugin.py` or the importer: `scripts/inspect-robots-smoke.sh`, with
  `pip install . "inspect-robots>=1.0.0"`, runs `inspect-robots analyze relia` on two real logs,
  as CI does.
- One change per branch and pull request, in one or two commits. Commit subjects follow
  Conventional Commits: `fix: ...`, `feat(report): ...`, lowercase, at most 72 characters.
- Fill in the pull request template, including what you did not check.

## Rules the code keeps

- **Core stays light.** `core/` and `checks/` import without torch, lerobot or a simulator
  (`tests/test_layout.py` checks it). Tests that need an extra use `pytest.importorskip`.
- **Test first for bugs.** Add a test that fails without the fix, and quote its failure in the
  pull request.
- **Every rate carries its sample size and a 95% interval** (`k/n`, Wilson), in output, docs and
  findings. Say what was not checked.
- **Exit codes mean something.** In new and changed commands, exit 1 is a measured result (a
  regression, an alarm, a trap) and bad input is exit 2 with a `relia:` message, never 1. A few
  older commands still exit 1 on bad input; `skills/relia/SKILL.md` lists which keep the rule.
- **No rollout outputs, clips, model weights or personal paths** in commits.

## Code layout

| Folder | Job | Modules |
|---|---|---|
| `core/` | rows, statistics, failure labels, reports and gates | `stats.py` (Wilson and Newcombe intervals, exact McNemar, episodes needed, an anytime-valid paired test), `report.py` (the HTML report and card, rebuilt from rows alone), `cards.py` (the --markdown cards of check-demos, check-server and guard), `gate.py` (fails only on a clear regression, corrected for many cells), `rank.py` (rank ranges for 3+ policies), `drift.py` (an anytime-valid alarm when success drops after deployment), `transfer.py` (sim against the real robot), `taxonomy.py` (failure labels from reward stages, per task, as data), `store.py` (one row per episode), `completeness.py` (episodes that left no result, and the rate if they had failed), `setup.py` (the code, versions, device and batch behind every row), `importer.py` (lerobot-eval output, inspect-robots logs and CSVs into rows), `inspect_plugin.py` (the `relia` analyzer for `inspect-robots analyze`), `review.py` (confirm or relabel failures), `check.py` (first-run traps and a time estimate), `demo.py` (the synthetic demo), `axes.py`, `envelope.py`, `ui.py`, `install.py` (the install command an error message gives) |
| `checks/` | before a run: is the setup what the policy was trained on? | `guard.py` (runs the checks, then starts your command only if they pass; `--save-ref`/`--ref` snapshots), `calibration.py` (joints against the recorded calibration), `camera.py` (reads frames from files or a camera, waiting for exposure to settle), `view_check.py` (camera shift, tilt, zoom and light on relia's stress scale; covered or blank frames), `sim_view.py` (`--sim-ref`: the same against a simulator's render, from edges alone), `robot_check.py` (a policy's cameras, sizes and joints against the robot), `preflight.py` (known traps in a lerobot-eval command and checkpoint config), `demos.py` (contradictory or cut-off demos), `dataset_stats.py` (dataset metadata without lerobot), `video_check.py` (video lengths against rows), `server_check.py` (a remote policy server's latency and outputs), `server_load.py` (the same server with several clients at once) |
| `sim/` | running policies in simulators, under stress | `run.py` (lerobot's own `rollout()` over seeded batches, clips for failures), `perturb.py` (stress axes at the observation/action boundary; severity 0 is a no-op), `fastsim.py` (speed-ups that leave rows bit-identical), `so101_sim.py` (a simulated SO-101 with the real follower's names and units), `so101_demo.py` (scripted picks recorded as a LeRobot dataset), `scripted.py`, `pose.py`, `clips.py` |
| `robot/` | real robots through lerobot | `lerobot_robot.py` (drives any lerobot robot, SO-101 or SimRobot, with a policy), `migrate.py` (old Hub checkpoints to lerobot 0.7's format) |
| `races/` | head-to-heads that stop when the answer is clear | `race.py` (two policies batch by batch on shared seeds), `race_eval.py` (two lerobot-eval commands chunk by chunk), `pick.py` (several checkpoints; drops each once beaten), `real.py` (real-robot pairs: a fresh placement per pair, a person marks success), `verify.py` (reruns stored batches and checks every row reproduces) |

`cli.py` holds the commands. `core/` and `checks/` import no torch or lerobot, so everything
above the simulator extra works on a plain install; `tests/test_layout.py` enforces that and the
import rules between folders. `scripts/gate.sh` runs lint, format and tests, and CI runs the same
script. `scripts/local-ci.sh [--sim]` runs CI's checks in a clean Linux container (Docker) from a
clone of HEAD; GitHub runs the sim job on every pull request that changes code
([ADR-007](docs/adr/007-simulator-tests-on-every-pr.md)).

## Proposing a benchmark or robot adapter

Open a feature request first with: the task and how success is decided, the rows relia would
store (task, seed, success, and what pairs two policies on the same start), a small sample file,
and how you'd check relia's numbers against the benchmark's own (`relia verify` on stored rows
should say "Reproduced"). An adapter lands with a test on synthetic traces that runs without the
benchmark installed.

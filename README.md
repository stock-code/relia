# relia

[![ci](https://github.com/stock-code/relia/actions/workflows/ci.yml/badge.svg)](https://github.com/stock-code/relia/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/relia-robotics)](https://pypi.org/project/relia-robotics/)
[![License: MIT](https://img.shields.io/badge/license-MIT-black)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-black)
[![reliarobotics.com](https://img.shields.io/badge/site-reliarobotics.com-black)](https://reliarobotics.com)

**A verdict you can trust about your robot policy: is it better, what breaks it, how it fails.**

relia answers three questions around a [LeRobot](https://github.com/huggingface/lerobot) policy,
on any machine with Python 3.12 or newer (no GPU, no torch):

- **Has the setup drifted since the demos were recorded?** `relia guard` compares the arm's
  calibration and the camera's view with the recorded ones and starts your command only if they
  match. A recalibrated joint, a moved camera or a covered lens stops it.
- **Is something silently wrong before training or evaluating?** `relia check-demos --stats-only`
  reads a dataset's metadata for traps such as near-zero std; `relia check-eval` checks a
  `lerobot-eval` command for known setup traps.
- **Is the new checkpoint really better?** `relia compare`, `gate` and `report` give paired
  verdicts with 95% intervals ("B is better by 15 points, +7 to +22", or "can't tell yet, about
  N more episodes would settle it") from `lerobot-eval` output, inspect-robots logs or a CSV.

With the simulator extra it also runs policies itself: hundreds of seeded episodes, stressed
along camera, motor and world axes, every failure labelled by the furthest stage it reached, and
`relia race` stops a head-to-head as soon as an anytime-valid test decides.

[![The report relia demo writes, on synthetic data](docs/assets/demo-report.png)](https://reliarobotics.com/demo/report)

*The report `relia demo` writes, on synthetic data: each rate with its interval and sample size,
the head-to-head verdict, and where each stress breaks a policy.*

Why this problem: reliability, not intelligence, is the bottleneck every part of robotics names.

## Try it in your browser (no install)

Drop a `lerobot-eval` file into [reliarobotics.com/check](https://reliarobotics.com/check/), work
out how many trials a comparison needs with the [calculator](https://reliarobotics.com/calculator/),
or read a [sample report](https://reliarobotics.com/demo/report) (synthetic data).

## Quickstart

The package is `relia-robotics`; the command and the import are `relia`.

```bash
pip install relia-robotics
relia demo --out relia-demo   # synthetic runs (marked as such), a gate verdict, relia-demo/report.html
```

It prints a summary and a gate verdict like this (synthetic data):

```text
- Head to head at baseline: candidate is better than current by 15 points (95% interval +7 to +22 points).
PASS: candidate vs current, 5 cells, family-wise 95%
  ...
  better      baseline: 75% -> 90% (n=200/200), change +5 to +24 points
  ...
  unsettled   latency 0.5: 88% -> 78% (n=60/60), change -28 to +9 points; ~234 episodes each would settle it
```

Then pick your job.

**1. Gate the robot before every session.** Once, after recording the demos, keep the
calibration and a camera frame; then every session compares with them (camera checks need
`pip install opencv-python`). `--save-ref` and `--ref` come in the release after 0.1.4; with
0.1.4, pass `--calibration-ref` and `--ref-image` as in [Real robot](#real-robot-so-101).

```bash
relia guard --save-ref setup --calibration <calibration.json> --capture 0   # once
relia guard --ref setup --calibration <calibration.json> --capture 0 -- <your command>   # every session
```

**2. Catch dataset and eval traps in seconds.**

```bash
relia check-demos lerobot/svla_so101_pickplace --stats-only   # a Hub dataset's metadata
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'
```

**3. Prove whether a new checkpoint beat the old one.** On the demo's rows here; turn your own
`lerobot-eval` output, inspect-robots logs or CSV into rows with `relia import` (below).

```bash
relia compare relia-demo/current relia-demo/candidate   # paired verdict with its 95% interval
relia gate relia-demo/current relia-demo/candidate   # for CI: exit 1 only on a clear regression
relia report relia-demo/current relia-demo/candidate --markdown   # a card for a PR or model card
```

## All commands

Every command below works after `pip install relia-robotics` (Python 3.12 or newer, no GPU)
unless its section says it needs the simulator extra, `pip install "relia-robotics[sim]"`, which
installs torch, lerobot 0.7.0 and the PushT and ALOHA simulators (Python 3.12 and 3.13; lerobot
0.7.0 pins numpy below 2.3, so not 3.14). From a checkout, `uv sync` (add `--extra sim`) and put
`uv run` in front: `uv run relia demo --out relia-demo`.

### Audit datasets and eval commands

`check-demos` without `--stats-only` reads the episodes through lerobot, and `race-eval` runs
`lerobot-eval`: both need `[sim]`. The rest need nothing extra.

```bash
relia check-demos <dataset dir or owner/name>  # before training: contradictory or cut-off demos
relia check-demos <before> --compare <after>  # contradiction shares and action ranges, before -> after
relia check-demos <dataset> --json  # the same as JSON, with the episodes to look at first
relia check-demos <dataset> --stats-only  # metadata only, no lerobot or torch: near-zero std, features without stats
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'  # known traps, before it runs
relia import <lerobot-eval output dir> --name pi05 --policy <checkpoint> --env libero \
  --out runs/pi05 --seed 1000   # judge lerobot-eval runs (LIBERO, any benchmark): compare, gate, report
relia import logs/run.json --name pi05_arm --out runs/pi05_arm   # an inspect-robots EvalLog (real or sim)
inspect-robots analyze relia logs/a.json logs/b.json --out cards   # the same verdicts inside inspect-robots: intervals, paired verdict, rank, card
relia import episodes.csv --name mine --out runs/mine   # any per-episode CSV: success, optional seed, task, axis, severity, label
relia race-eval --a "lerobot-eval <A's flags>" --b "lerobot-eval <B's flags>" --env libero \
  --out runs/race_ab --chunk 10 --max 200   # lerobot-eval on the same seeds until the test decides
```

### Compare, rank and gate in CI

```bash
relia compare runs/act/episodes.jsonl runs/act_replan50/episodes.jsonl   # says if paired; --shared pairs on the seeds both share
relia gate runs/act/episodes.jsonl runs/act_replan50/episodes.jsonl   # CI: exit 1 on a clear regression
relia gate --main runs/pick_*/act/episodes.jsonl --candidate runs/pick_*/act_v2/episodes.jsonl  # every stress cell in one pass
relia rank runs/*/episodes.jsonl   # 3+ policies: rank ranges, which gaps are real; also any CSV (--policy-col, --score-col)
relia drift runs/deployed --baseline runs/accepted   # after deployment: exit 1 when success drops
relia report runs/act/episodes.jsonl --out report.html --published act=0.83
relia report runs/act/episodes.jsonl --markdown   # paste-ready card for a model card or PR
relia report runs/pick_*/act/episodes.jsonl --combine --out report.html  # one run per cell folder (relia pick)
```

In another repository's CI, the composite Action runs `relia gate` and fails the job only on a
clear regression ([action.yml](action.yml)):

```yaml
- uses: stock-code/relia@main
  with:
    main: runs/main/episodes.jsonl
    candidate: runs/candidate/episodes.jsonl
```

For per-cell `relia pick` folders, give one path or glob per line; the `verdict` output is
`error` on bad input.

### Real robot (SO-101)

`check-robot`, `check-calibration` and `guard --calibration` need nothing extra; the camera
checks need OpenCV and Pillow, and driving the arm needs `[sim]`.

```bash
relia check-robot --policy <checkpoint> --camera front=0 --camera wrist=1   # inputs it trained on?
relia check-calibration <calibration.json>   # SO-101 zeros where the simulator's are?
relia check-calibration <calibration.json> --against <recorded.json>  # any arm: moved since the demos were recorded?
relia check-view <training dataset> --camera front --capture 0   # camera or light moved since training?
relia guard --calibration <calibration.json> --calibration-ref <recorded.json> --ref-image ref.png --capture 0 \
  -- lerobot-record <your flags>   # all checks first; your command starts only if they pass (exit 1 if not)
relia guard --save-ref setup --calibration <calibration.json> --capture 0   # after recording: keep both as the baseline
relia guard --ref setup --calibration <calibration.json> --capture 0 -- <your command>   # each session: compare with it
relia replay-scripted --robot so101 --port <port> --out runs/scripted-arm  # setup check, no policy
relia race-real --a <current> --b <candidate> --task "cube into bin" --out runs/cube \
  --robot so101 --port /dev/tty.usbmodem1 --camera front=0 --demos <training dataset>   # real arm: view checked first; you place and mark (--sheet sheet.html: printable grid)
relia race-real --a <current> --b <candidate> --task "transfer cube" --out runs/simab \
  --robot sim --sim-env aloha --sim-task AlohaTransferCube-v0   # same loop on lerobot's SimRobot
```

### Evaluate and stress-test

These run policies in the simulators, so they need `[sim]`.

```bash
relia check --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0   # 2 episodes, known traps, how long a full run takes here
relia run --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0 --name act --out runs/act --n 200 --n-stress 40
relia race --a <current policy> --b <candidate> --env aloha --task AlohaTransferCube-v0 \
  --out runs/race --max 500    # stops when the paired evidence decides
relia pick --policy <ckpt 20k> --policy <ckpt 40k> --policy <ckpt 60k> --env aloha \
  --task AlohaTransferCube-v0 --out runs/pick   # before the robot: drops each checkpoint once beaten (--axis latency: under stress)
```

### Verify and review

`verify` reruns simulator rows (`[sim]`); `review` needs nothing extra.

```bash
relia verify runs/act/episodes.jsonl   # rerun 3 stored batches; exit 1 if any row differs
relia verify runs/pick/ckpt/episodes.jsonl --batches 10  # so101-sim rows: rerun on stored placements
relia review runs/act          # confirm or relabel failures; the report shows rule accuracy
```

Real robot sessions (SO-101 setup, the session flow, how many pairs to expect): [docs/real-robot.md](docs/real-robot.md).

Old Hub checkpoints need converting to lerobot 0.7's format first:
`uv run python scripts/migrate_checkpoint.py --pretrained-path <hub id> --output-dir <dir>`.
On macOS, ALOHA runs in the main process (relia does this for you).

**Linux (CI).** Checked on Ubuntu 26.04 arm64, CPU only. Install a C compiler and the headless
rendering libraries first (`apt install build-essential libegl1 libosmesa6 ffmpeg`) and set
`MUJOCO_GL=egl` (or `osmesa`). `--device auto`, the default, picks cuda, then mps, then cpu.
Rows reproduce on the machine that made them, not across machines: make the baseline and the
candidate on the same kind of machine before comparing them; `compare` and `gate` say when
they were not.

**Coding agents.** [`skills/relia/SKILL.md`](skills/relia/SKILL.md) tells an agent which
command fits which moment, the exit codes, and what to report. `relia compare --json` and
`relia gate --json` print the verdict and its intervals as JSON, with the same exit codes.

**Results and project files.** What relia has measured: [docs/findings.md](docs/findings.md).
How to contribute: [CONTRIBUTING.md](CONTRIBUTING.md). Reporting a vulnerability:
[SECURITY.md](SECURITY.md). Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## How it works

| Folder | Job | Modules |
|---|---|---|
| `core/` | rows, statistics, failure labels, reports and gates | `stats.py` (Wilson and Newcombe intervals, exact McNemar, episodes needed, an anytime-valid paired test), `report.py` (the HTML report and card, rebuilt from rows alone), `gate.py` (fails only on a clear regression, corrected for many cells), `rank.py` (rank ranges for 3+ policies), `drift.py` (an anytime-valid alarm when success drops after deployment), `taxonomy.py` (failure labels from reward stages, per task, as data), `store.py` (one row per episode), `setup.py` (the code, versions, device and batch behind every row), `importer.py` (lerobot-eval output, inspect-robots logs and CSVs into rows), `inspect_plugin.py` (the `relia` analyzer for `inspect-robots analyze`), `review.py` (confirm or relabel failures), `check.py` (first-run traps and a time estimate), `demo.py` (the synthetic demo), `axes.py`, `envelope.py`, `ui.py` |
| `checks/` | before a run: is the setup what the policy was trained on? | `guard.py` (runs the checks, then starts your command only if they pass; `--save-ref`/`--ref` snapshots), `calibration.py` (joints against the recorded calibration), `camera.py` (reads frames from files or a camera, waiting for exposure to settle), `view_check.py` (camera shift, tilt, zoom and light on relia's stress scale; covered or blank frames), `robot_check.py` (a policy's cameras, sizes and joints against the robot), `preflight.py` (known traps in a lerobot-eval command and checkpoint config), `demos.py` (contradictory or cut-off demos), `dataset_stats.py` (dataset metadata without lerobot) |
| `sim/` | running policies in simulators, under stress | `run.py` (lerobot's own `rollout()` over seeded batches, clips for failures), `perturb.py` (stress axes at the observation/action boundary; severity 0 is a no-op), `fastsim.py` (speed-ups that leave rows bit-identical), `so101_sim.py` (a simulated SO-101 with the real follower's names and units), `so101_demo.py` (scripted picks recorded as a LeRobot dataset), `scripted.py`, `pose.py`, `clips.py` |
| `robot/` | real robots through lerobot | `lerobot_robot.py` (drives any lerobot robot, SO-101 or SimRobot, with a policy), `migrate.py` (old Hub checkpoints to lerobot 0.7's format) |
| `races/` | head-to-heads that stop when the answer is clear | `race.py` (two policies batch by batch on shared seeds), `race_eval.py` (two lerobot-eval commands chunk by chunk), `pick.py` (several checkpoints; drops each once beaten), `real.py` (real-robot pairs: a fresh placement per pair, a person marks success), `verify.py` (reruns stored batches and checks every row reproduces) |

`cli.py` holds the commands. `core/` and `checks/` import no torch or lerobot, so everything
above the simulator extra works on a plain install; `tests/test_layout.py` enforces that and the
import rules between folders. `scripts/gate.sh` runs lint, format and tests, and CI runs the same
script. `scripts/local-ci.sh [--sim]` runs CI's checks in a clean Linux container (Docker) from a
clone of HEAD; GitHub runs the sim job on every pull request that changes code
([ADR-007](docs/adr/007-simulator-tests-on-every-pr.md)).

## Status

On PyPI as `relia-robotics` (0.1.4). Pre-run checks: `guard` (calibration, camera view, robot
inputs, eval command), `check-demos --stats-only` and `check-eval`. Judges `lerobot-eval` output
from any benchmark (LIBERO: 2,400 SmolVLA episodes), inspect-robots logs (also as an inspect-robots
analyzer) and CSVs. Runs ALOHA (ACT, SmolVLA), PushT (Diffusion) and a simulated SO-101 itself.
Results: [docs/findings.md](docs/findings.md). Decisions: `docs/adr/`. Head to head with
`lerobot-eval`: `docs/competitive-benchmark.md`.

## License

MIT. See [LICENSE](LICENSE).

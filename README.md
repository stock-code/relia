# relia

[![ci](https://github.com/stock-code/relia/actions/workflows/ci.yml/badge.svg)](https://github.com/stock-code/relia/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/relia-robotics)](https://pypi.org/project/relia-robotics/)
[![License: MIT](https://img.shields.io/badge/license-MIT-black)](https://github.com/stock-code/relia/blob/main/LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-black)
[![reliarobotics.com](https://img.shields.io/badge/site-reliarobotics.com-black)](https://reliarobotics.com)

relia is a command-line tool for people training and evaluating robot policies. It catches
setup mistakes before you spend a run, and it tells you whether a new policy is really better
than the old one, with error bars, instead of leaving you to guess from a handful of trials. It
reads [LeRobot](https://github.com/huggingface/lerobot), OpenPI and Isaac-GR00T datasets, probes
their policy servers, and judges evaluation results from `lerobot-eval`, inspect-robots, AI2
vla-evaluation-harness and NVIDIA IsaacLab-Arena directly.

[![The report relia demo writes, on synthetic data](https://raw.githubusercontent.com/stock-code/relia/main/docs/assets/demo-report.png)](https://reliarobotics.com/demo/report)

*The report `relia demo` writes (made-up data): each success rate with its 95% interval and
number of episodes, which policy is better, and how far each one degrades under a darker camera
image or delayed commands.*

**Why it matters.** Robot evaluations are small and noisy. 14 successes out of 20 against 17 out
of 20 looks like a win, but the true difference could be anywhere from 11 points worse to 39
points better. Telling 70% from 85% reliably takes about 120 episodes per policy. relia says which
case you are in, and how many more episodes would settle it.

## Install

Python 3.12 or newer. No GPU, no torch.

```bash
uv tool install relia-robotics
```

Or in a virtual environment (on macOS, `pip install` into Homebrew's Python is refused):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install relia-robotics
```

The package is `relia-robotics`; the command is `relia`.

## Try it (1 minute, no robot)

```bash
relia demo --out relia-demo
```

It makes up two policies, `current` and `candidate`, and writes `relia-demo/report.html` (the
picture above). It prints, among other lines:

```text
- current succeeds 75% of the time (69–80%, n=200).
- candidate succeeds 90% of the time (84–93%, n=200).
- Head to head at baseline: candidate is better than current by 15 points (95% interval +7 to +22 points).
```

Read it as: over 200 episodes each, the true rates are very likely inside those ranges, and the
candidate is better by somewhere between 7 and 22 points. When a range crosses zero, relia says
"can't tell yet" instead of picking a winner.

## What you can do with it

**1. Find out if a new checkpoint is really better.** On the demo's results:

```bash
relia compare relia-demo/current relia-demo/candidate   # which is better, and by how much
relia gate relia-demo/current relia-demo/candidate      # for CI: fails only if clearly worse
relia report relia-demo/current relia-demo/candidate --markdown   # a table for a PR
```

For your own results, point the same commands at the two `lerobot-eval` output folders. An
inspect-robots log, an AI2 vla-evaluation-harness recording or `*_aggregate.json`, an
IsaacLab-Arena results folder (`episode_results*.jsonl`), or a CSV with one row per episode works
the same way:

```bash
relia compare <old eval folder> <new eval folder>
```

`relia import` keeps a normalized copy and lets you name the checkpoint, benchmark and `--seed`
(lerobot-eval before 0.7.1 records no seeds, so a direct read assumes its default, 1000):

```bash
relia import <old eval folder> --name old --policy <old checkpoint> --env libero --out runs/old
relia import <new eval folder> --name new --policy <new checkpoint> --env libero --out runs/new
relia compare runs/old runs/new
```

If the same checkpoints ran in simulation and on the real robot, `relia transfer` shows how far
the simulator is from the robot, and whether the checkpoint that wins in simulation also wins on
the robot. It is new: so far it has only run on simulator results, not on a real robot's.

```bash
relia transfer --pair old=<old sim results>:<old robot results> \
  --pair new=<new sim results>:<new robot results>
```

In another repository's CI, the [GitHub Action](https://github.com/stock-code/relia/blob/main/action.yml) (`uses: stock-code/relia@main`)
runs `relia gate` on two result files or evaluation outputs, on success or (`metric: score`) on
mean partial credit. More: [comparing, ranking and gating](https://github.com/stock-code/relia/blob/main/docs/commands.md#compare-rank-and-gate-in-ci).
Before a training job, `uses: stock-code/relia/actions/audit-datasets@main` checks datasets'
normalization stats the same way ([action](https://github.com/stock-code/relia/blob/main/actions/audit-datasets/action.yml)).

**2. Check an eval command before you run it.** relia knows setup mistakes that silently ruin
`lerobot-eval` runs, such as a camera resolution the checkpoint wasn't trained on:

```bash
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'
```

For that command it finds two problems, each with the flag that fixes it. In CI,
`uses: stock-code/relia/actions/check-eval@main` checks the command before the GPU job starts
([action](https://github.com/stock-code/relia/blob/main/actions/check-eval/action.yml)). More:
[dataset and eval checks](https://github.com/stock-code/relia/blob/main/docs/commands.md#audit-datasets-and-eval-commands).

**3. Check a dataset before you train.** Reads only the dataset's metadata, from the Hugging
Face Hub or a local folder, and flags known problems such as a feature that never varies. It
reads a LeRobot dataset (v2.1 too), an OpenPI `norm_stats.json`, or an Isaac-GR00T `meta/stats.json` +
`meta/modality.json`:

```bash
relia check-demos lerobot/svla_so101_pickplace --stats-only
```

`--videos-only` checks a dataset folder on your disk instead: is each episode's video as long as
its rows? Cutting a v3.0 dataset into v2.1 episodes with `ffmpeg -ss ... -c copy` can leave every
image late against the robot's actions, and training gives no error. It can't find a shift that
keeps the video's length. It needs two libraries (OpenCV, and pyarrow for v3.0 datasets):

```bash
uv tool install "relia-robotics[camera]" --with pyarrow
relia check-demos <dataset folder> --videos-only
```

**Check a policy server before a session.** `relia check-server` calls a running server
(HTTP, OpenPI's websocket or Isaac-GR00T's ZMQ) and fails when its round trip misses the chunk
deadline, its actions are NaN or change shape, or they fall outside the training data's action
range (`--stats`). `--markdown` prints a card to paste into an issue. The websocket and ZMQ
clients need the `server` extra (`uv tool install "relia-robotics[server]"`):

```bash
relia check-server ws://<host>:8000 --fps 15 --chunk-size 10 \
  --stats lerobot/svla_so101_pickplace --markdown
```

If several robots share the server, `--concurrency 4` also asks from 4 clients at once. With a
list of consecutive observations in `--obs`, relia measures how far the actions jump from one
chunk to the next, and `--max-boundary-jump` sets a limit. Neither has been tried on a real GR00T
or OpenPI model yet.

**4. Check the robot hasn't changed since you recorded the demos** (SO-101 or another LeRobot
arm, plus a camera). Once, right after recording, save
the arm's calibration and a camera frame; then start every session through `relia guard`, which
runs your command only if the calibration and camera view still match. A recalibrated joint or
a moved or covered camera stops it.

```bash
relia guard --save-ref setup --calibration <calibration file> --capture 0          # once
relia guard --ref setup --calibration <calibration file> --capture 0 -- <command>  # each time
```

The calibration file is the one LeRobot wrote when you calibrated the arm:
`~/.cache/huggingface/lerobot/calibration/robots/<robot type>/<robot id>.json`, for example
`robots/so_follower/follower.json`. `--capture 0` is the first camera. The camera check needs
OpenCV, which the `camera` extra adds:

```bash
uv tool install "relia-robotics[camera]"
```

For a policy trained in simulation,
`relia guard --ref-image <render> --live-image <camera photo> --sim-ref` checks that the camera
sits where the simulator's does. It compares where things are, not light, colour or texture. It has
not yet been tried with a real camera against its own simulator.

More: the
[real-robot commands](https://github.com/stock-code/relia/blob/main/docs/commands.md#real-robot-so-101) and the
[real-robot guide](https://github.com/stock-code/relia/blob/main/docs/real-robot.md).

**5. Run policies in simulation and stress-test them** (optional, heavy: installs torch,
lerobot 0.7 and the ALOHA and PushT simulators; Python 3.12 or 3.13):

```bash
uv tool install "relia-robotics[sim]"
relia check --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0
```

`relia check` runs 2 episodes, flags known problems and estimates how long a full run takes.
`relia run` then runs hundreds of seeded episodes under a darker camera, sensor noise, delayed
commands, moved objects and more, and labels each failure by how far the robot got. More:
[simulator commands](https://github.com/stock-code/relia/blob/main/docs/commands.md#evaluate-and-stress-test).

Or skip installing: paste a `lerobot-eval` command into
[reliarobotics.com/preflight](https://reliarobotics.com/preflight/) to catch setup mistakes before
the run (it reads the checkpoint's `config.json` from the Hugging Face Hub), drop a `lerobot-eval`
results file into [reliarobotics.com/check](https://reliarobotics.com/check/), audit a dataset's
normalization stats at [reliarobotics.com/audit](https://reliarobotics.com/audit/), see whether
the checkpoint that wins in simulation also wins on the real robot at
[reliarobotics.com/transfer](https://reliarobotics.com/transfer/), work out how many trials a
comparison needs with the [calculator](https://reliarobotics.com/calculator/), or open the
[sample report](https://reliarobotics.com/demo/report).

## Documentation

- [All commands](https://github.com/stock-code/relia/blob/main/docs/commands.md), grouped by job, with the notes for Linux and older checkpoints
- [Real robot sessions](https://github.com/stock-code/relia/blob/main/docs/real-robot.md): SO-101 setup, the session flow, how many pairs to expect
- [What relia has measured](https://github.com/stock-code/relia/blob/main/docs/findings.md), with sample sizes
- [For coding agents](https://github.com/stock-code/relia/blob/main/skills/relia/SKILL.md): which command fits which moment, exit codes, JSON output

## How it works

relia keeps one row per episode: did it succeed, which start (seed) it ran from, the task, and
any stress applied. Every number it prints is computed from those rows, so a report can always
be rebuilt and checked. Success rates get 95% intervals (Wilson). When two policies ran from the
same starts, relia compares them start by start (paired), which usually needs fewer episodes than
comparing two averages. A race stops as soon as a test built for checking as you go decides, so
stopping early doesn't create false wins. relia never trains or changes your policy.

## Status

On PyPI as `relia-robotics`. Pre-run checks: `guard` (calibration, camera view, robot
inputs, eval command, policy server), `check-demos --stats-only` (LeRobot, OpenPI and GR00T stats), `check-eval`
and `check-server` (a remote policy server's latency and outputs). Judges `lerobot-eval` output
from any benchmark (LIBERO: 2,400 SmolVLA episodes), inspect-robots logs (also as an inspect-robots
analyzer), AI2 vla-evaluation-harness recordings, IsaacLab-Arena results (with partial credit)
and CSVs. Runs ALOHA (ACT, SmolVLA), PushT (Diffusion) and a simulated SO-101 itself.
Results: [docs/findings.md](https://github.com/stock-code/relia/blob/main/docs/findings.md). Decisions: `docs/adr/`. Head to head with
`lerobot-eval`: `docs/competitive-benchmark.md`.

## Contribute

Bug reports, benchmark adapters and fixes are welcome: see [CONTRIBUTING.md](https://github.com/stock-code/relia/blob/main/CONTRIBUTING.md)
for setup, the code layout and the rules every change keeps. Reporting a vulnerability:
[SECURITY.md](https://github.com/stock-code/relia/blob/main/SECURITY.md). Conduct: [CODE_OF_CONDUCT.md](https://github.com/stock-code/relia/blob/main/CODE_OF_CONDUCT.md).

## License

MIT. See [LICENSE](https://github.com/stock-code/relia/blob/main/LICENSE).

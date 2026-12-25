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

**Why it matters.** 14 successes out of 20 against 17 out of 20 looks like a win, but the true
difference could be anywhere from 11 points worse to 39 points better. Telling 70% from 85%
reliably takes about 120 episodes per policy. relia says which case you are in, and how many more
episodes would settle it.

I build it while testing and debugging robot policies on an SO-101 arm at home.

![Validate before you train or evaluate, protect before the arm moves, evaluate after the runs](https://raw.githubusercontent.com/stock-code/relia/main/docs/assets/workflow.svg)

## Try it in your browser (nothing to install)

| You have | relia tells you | Open |
|---|---|---|
| a dataset on the Hugging Face Hub | known problems in its normalization stats, before you train | [audit](https://reliarobotics.com/audit/) |
| a `lerobot-eval` command | which setup mistakes to fix before the run | [preflight](https://reliarobotics.com/preflight/) |
| results from one or two evaluations | which policy is better, or that it can't tell yet | [check](https://reliarobotics.com/check/) |
| sim and real-robot results | whether sim's winner also wins on the robot | [transfer](https://reliarobotics.com/transfer/) |
| a comparison to plan | how many trials you need | [calculator](https://reliarobotics.com/calculator/) |

Files you drop stay in your browser.

[![The report relia demo writes, on synthetic data](https://raw.githubusercontent.com/stock-code/relia/main/docs/assets/demo-report.png)](https://reliarobotics.com/demo/report)

*The report `relia demo` writes (made-up data): each success rate with its 95% interval and
number of episodes, which policy is better, and how far each one degrades under a darker camera
image or delayed commands. [Open it](https://reliarobotics.com/demo/report).*

## Install

Python 3.12 or newer. No GPU, no torch.

```bash
uv tool install relia-robotics
```

Or in a virtual environment (on macOS, `pip install` into Homebrew's Python is refused):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install relia-robotics
```

The package is `relia-robotics`; the command is `relia`. Some checks below need an extra. Name all
you want in one command, such as `uv tool install "relia-robotics[camera,server]"`: each
`uv tool install` replaces the one before.

Then, with no robot and no data:

```bash
relia demo --out relia-demo
```

It makes up two policies, writes the report above, and prints, among other lines:

```text
- current succeeds 75% of the time (69–80%, n=200).
- candidate succeeds 90% of the time (84–93%, n=200).
- Head to head at baseline: candidate is better than current by 15 points (95% interval +7 to +22 points).
```

So the candidate is better by somewhere between 7 and 22 points. When that range crosses zero,
relia says "can't tell yet" instead of picking a winner.

## Use it with a coding agent

Paste this into Claude Code, Codex, Cursor or Gemini CLI:

```text
Read https://raw.githubusercontent.com/stock-code/relia/main/AGENTS.md and use
relia to check my robot-learning work. Ask me what I have: a dataset, a lerobot-eval
command, results from two policies, or a robot setup. Run the check that fits, then
tell me what it found and what it did not check. Do not start anything that moves a
robot.
```

[AGENTS.md](https://github.com/stock-code/relia/blob/main/AGENTS.md) tells it which command fits.

## What you can do with it

### 1. Validate, before you train or evaluate

```bash
relia check-demos lerobot/svla_so101_pickplace --stats-only
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'
relia check-server ws://<host>:8000 --fps 15 --chunk-size 10 \
  --stats lerobot/svla_so101_pickplace --markdown
```

- **`check-demos --stats-only`** reads a dataset's metadata, from the Hub or a folder, and flags
  problems such as a feature that never varies. LeRobot (v2.1 too), an OpenPI `norm_stats.json`, or
  an Isaac-GR00T `stats.json` + `modality.json`.
- **`check-demos <dataset folder> --videos-only`** finds episodes whose video is longer or
  shorter than their rows, a mistake that training doesn't report. Needs
  `uv tool install "relia-robotics[camera]" --with pyarrow`.
- **`check-eval`** names setup mistakes that silently ruin a run, such as the wrong camera
  resolution. For the command above it finds two, each with the flag that fixes it.
- **`check-server`** calls a running policy server (HTTP, OpenPI or Isaac-GR00T) and fails when it
  misses the action deadline or its actions are NaN, change shape or leave the training range.
  Needs `uv tool install "relia-robotics[server]"`. `--concurrency 4` and `--max-boundary-jump`
  are new: not yet tried on a real GR00T or OpenPI model.

More: [dataset and eval checks](https://github.com/stock-code/relia/blob/main/docs/commands.md#audit-datasets-and-eval-commands).

### 2. Protect, before the arm moves

For an SO-101 or another LeRobot arm with a camera. Save the calibration and a camera frame right
after recording. Then `relia guard` starts your command only if both still match: a recalibrated
joint or a moved or covered camera stops it.

```bash
uv tool install "relia-robotics[camera]"
relia guard --save-ref setup --calibration <calibration file> --capture 0          # once
relia guard --ref setup --calibration <calibration file> --capture 0 -- <command>  # each time
```

LeRobot keeps the calibration file in
`~/.cache/huggingface/lerobot/calibration/robots/<robot type>/<robot id>.json`.

For a policy trained in simulation,
`relia guard --ref-image <render> --live-image <camera photo> --sim-ref` checks that the camera
sits where the simulator's does. It ignores light, colour and texture, and has not yet been tried
with a real camera against its own simulator.

More: the
[real-robot commands](https://github.com/stock-code/relia/blob/main/docs/commands.md#real-robot-so-101) and the
[real-robot guide](https://github.com/stock-code/relia/blob/main/docs/real-robot.md).

### 3. Evaluate, after the runs

```bash
relia compare relia-demo/current relia-demo/candidate   # which is better, and by how much
relia gate relia-demo/current relia-demo/candidate      # for CI: fails only if clearly worse
relia report relia-demo/current relia-demo/candidate --markdown   # a table for a PR
```

For your own results, give it two `lerobot-eval` output folders, inspect-robots logs, AI2
vla-evaluation-harness recordings, IsaacLab-Arena results folders, or CSVs with one row per
episode. `relia rank` orders three or more policies.

If the same checkpoints also ran on the real robot, `relia transfer` shows how far the simulator is
from it, and whether sim's winner wins there too. It is new: so far it has only run on simulator
results, not on a real robot's.

```bash
relia transfer --pair old=<old sim results>:<old robot results> \
  --pair new=<new sim results>:<new robot results>
```

More: [comparing, ranking and gating](https://github.com/stock-code/relia/blob/main/docs/commands.md#compare-rank-and-gate-in-ci).

### Also

- **In CI:** `uses: stock-code/relia@main` runs
  [`relia gate`](https://github.com/stock-code/relia/blob/main/action.yml) on two results. There are
  actions for [dataset checks](https://github.com/stock-code/relia/blob/main/actions/audit-datasets/action.yml) and
  [eval commands](https://github.com/stock-code/relia/blob/main/actions/check-eval/action.yml) too.
- **In simulation (optional, heavy):** `uv tool install "relia-robotics[sim]"` adds torch, lerobot 0.7
  and the ALOHA and PushT simulators (Python 3.12 or 3.13). `relia run` puts a policy through
  hundreds of episodes with a darker camera, sensor noise, delayed commands and moved objects:
  [simulator commands](https://github.com/stock-code/relia/blob/main/docs/commands.md#evaluate-and-stress-test).

## What it found on the Hugging Face Hub

- 84 of 170 random public LeRobot datasets with readable stats store a camera std that can't be
  right (49%, 95% interval 42 to 57%).
- 17 of 118 random public LIBERO checkpoints run under the plain `lerobot-eval` command with a known
  setup trap and no error (14%, 9 to 22%). lerobot stops with an error on 74 more. Read from their
  configs. We first said 25: relia had missed most of the ones lerobot refuses.
- relia was wrong too: in a random sample of GR00T datasets, 33 of its 46 warnings about a still
  state were false (72%, 57 to 83%). Fixed.

Methods and what was not checked: [findings 18 to 20](https://github.com/stock-code/relia/blob/main/docs/findings.md),
or the [short versions](https://reliarobotics.com/findings/).

## Documentation

- [All commands](https://github.com/stock-code/relia/blob/main/docs/commands.md), grouped by job, with the notes for Linux and older checkpoints
- [Real robot sessions](https://github.com/stock-code/relia/blob/main/docs/real-robot.md): SO-101 setup, the session flow, how many pairs to expect
- For coding agents: [AGENTS.md](https://github.com/stock-code/relia/blob/main/AGENTS.md) to start, and the [full skill](https://github.com/stock-code/relia/blob/main/skills/relia/SKILL.md) with every command, exit code and JSON field
- [Head to head with `lerobot-eval`](https://github.com/stock-code/relia/blob/main/docs/competitive-benchmark.md), and the [decisions](https://github.com/stock-code/relia/tree/main/docs/adr) behind relia

## How it works

relia keeps one row per episode: did it succeed, which start (seed) it ran from, the task, and
any stress applied. Every number it prints is computed from those rows, so a report can always
be rebuilt and checked. Success rates get 95% intervals (Wilson). When two policies ran from the
same starts, relia compares them start by start (paired), which usually needs fewer episodes than
comparing two averages. A race stops as soon as a test built for checking as you go decides, so
stopping early doesn't create false wins. relia never trains or changes your policy.

## Contribute

Bug reports, benchmark adapters and fixes are welcome: see [CONTRIBUTING.md](https://github.com/stock-code/relia/blob/main/CONTRIBUTING.md)
for setup, the code layout and the rules every change keeps. Reporting a vulnerability:
[SECURITY.md](https://github.com/stock-code/relia/blob/main/SECURITY.md). Conduct: [CODE_OF_CONDUCT.md](https://github.com/stock-code/relia/blob/main/CODE_OF_CONDUCT.md).

## License

MIT. See [LICENSE](https://github.com/stock-code/relia/blob/main/LICENSE).

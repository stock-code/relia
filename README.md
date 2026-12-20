# relia

[![ci](https://github.com/stock-code/relia/actions/workflows/ci.yml/badge.svg)](https://github.com/stock-code/relia/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/relia-robotics)](https://pypi.org/project/relia-robotics/)
[![License: MIT](https://img.shields.io/badge/license-MIT-black)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-black)
[![reliarobotics.com](https://img.shields.io/badge/site-reliarobotics.com-black)](https://reliarobotics.com)

relia is a command-line tool for people training robot policies with
[LeRobot](https://github.com/huggingface/lerobot). It catches setup mistakes before you spend
a run, and it tells you whether a new policy is really better than the old one, with error bars,
instead of leaving you to guess from a handful of trials.

[![The report relia demo writes, on synthetic data](docs/assets/demo-report.png)](https://reliarobotics.com/demo/report)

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

For your own results, import each `lerobot-eval` output folder first (a CSV with one row per
episode works too), naming the checkpoint and the benchmark it ran on, then run the same
commands on `runs/old` and `runs/new`:

```bash
relia import <old eval folder> --name old --policy <old checkpoint> --env libero --out runs/old
relia import <new eval folder> --name new --policy <new checkpoint> --env libero --out runs/new
relia compare runs/old runs/new
```

**2. Check an eval command before you run it.** relia knows setup mistakes that silently ruin
`lerobot-eval` runs, such as a camera resolution the checkpoint wasn't trained on:

```bash
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'
```

For that command it finds two problems, each with the flag that fixes it.

**3. Check a dataset before you train.** Reads only the dataset's metadata, from the Hugging
Face Hub or a local folder, and flags known problems such as a feature that never varies:

```bash
relia check-demos lerobot/svla_so101_pickplace --stats-only
```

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
`robots/so_follower/follower.json`. `--capture 0` is the first camera. `--save-ref` and `--ref`
are newer than relia 0.1.4 on PyPI. The camera check also needs OpenCV and Pillow, so until
the next release install it like this:

```bash
uv tool install git+https://github.com/stock-code/relia --with opencv-python --with pillow
```

With 0.1.4, pass the saved files directly: `--calibration-ref <saved copy> --ref-image <saved frame>`.

**5. Run policies in simulation and stress-test them** (optional, heavy: installs torch,
lerobot 0.7 and the ALOHA and PushT simulators; Python 3.12 or 3.13):

```bash
uv tool install "relia-robotics[sim]"
relia check --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0
```

`relia check` runs 2 episodes, flags known problems and estimates how long a full run takes.
`relia run` then runs hundreds of seeded episodes under a darker camera, sensor noise, delayed
commands, moved objects and more, and labels each failure by how far the robot got.

Or skip installing: drop a `lerobot-eval` results file into
[reliarobotics.com/check](https://reliarobotics.com/check/), work out how many trials a
comparison needs with the [calculator](https://reliarobotics.com/calculator/), or open the
[sample report](https://reliarobotics.com/demo/report).

## All commands

Every command, grouped by job. Each works after the install above unless its group says it needs
the simulator extra, `relia-robotics[sim]`. From a clone of this repository, run `uv sync` (add
`--extra sim`) and put `uv run` in front: `uv run relia demo --out relia-demo`. Every command
has `--help`.

### Audit datasets and eval commands

`check-demos` without `--stats-only` reads the episodes through lerobot, and `race-eval` runs
`lerobot-eval`: both need `[sim]`. The rest need nothing extra.

<details><summary>Show commands</summary>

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

</details>

### Compare, rank and gate in CI

<details><summary>Show commands</summary>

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

</details>

In another repository's CI, the composite Action runs `relia gate` and fails the job only on a
clear regression ([action.yml](action.yml)):

<details><summary>Show example</summary>

```yaml
- uses: stock-code/relia@main
  with:
    main: runs/main/episodes.jsonl
    candidate: runs/candidate/episodes.jsonl
```

</details>

For per-cell `relia pick` folders, give one path or glob per line; the `verdict` output is
`error` on bad input.

### Real robot (SO-101)

`check-robot`, `check-calibration` and `guard --calibration` need nothing extra; the camera
checks need OpenCV and Pillow, and driving the arm needs `[sim]`.

<details><summary>Show commands</summary>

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

</details>

### Evaluate and stress-test

These run policies in the simulators, so they need `[sim]`.

<details><summary>Show commands</summary>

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

</details>

### Verify and review

`verify` reruns simulator rows (`[sim]`); `review` needs nothing extra.

<details><summary>Show commands</summary>

```bash
relia verify runs/act/episodes.jsonl   # rerun 3 stored batches; exit 1 if any row differs
relia verify runs/pick/ckpt/episodes.jsonl --batches 10  # so101-sim rows: rerun on stored placements
relia review runs/act          # confirm or relabel failures; the report shows rule accuracy
```

</details>

## Notes and links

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

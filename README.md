# relia

[![ci](https://github.com/stock-code/relia/actions/workflows/ci.yml/badge.svg)](https://github.com/stock-code/relia/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-black)
[![reliarobotics.com](https://img.shields.io/badge/site-reliarobotics.com-black)](https://reliarobotics.com)

**A verdict you can trust about your robot policy: is it better, what breaks it, how it fails.**

Give relia a [LeRobot](https://github.com/huggingface/lerobot) policy and a simulated task. It runs
hundreds of seeded episodes, stresses the policy along camera, motor and world axes, and writes
one self-contained HTML report:

- **How reliable is it?** Success with a 95% interval and sample size, next to the model card's
  claim, plus how many episodes a sharper answer would take.
- **What breaks it?** A success curve per stress axis (darker light, sensor noise, occlusion,
  shifted, tilted or closer camera, motor noise, control latency, moved objects) with the severity
  where it clearly breaks.
- **How does it fail?** Every failed episode labelled by the furthest stage it held (from the
  simulator's own stage checks, plus relia's own check for contact by any robot part), with example clips.
- **Is the other policy better?** Paired on identical seeds and stress draws: "B is better by
  N points", "no meaningful difference", or "can't tell yet, about N more episodes would settle it".
  `relia race` runs both policies on the same seeds and stops as soon as an anytime-valid test
  decides, so a comparison costs only the episodes the answer needs.

Why this problem: reliability, not intelligence, is the bottleneck every part of robotics names.

## Try it in your browser (no install)

Drop a `lerobot-eval` file into [reliarobotics.com/check](https://reliarobotics.com/check/), work
out how many trials a comparison needs with the [calculator](https://reliarobotics.com/calculator/),
or read a [sample report](https://reliarobotics.com/demo/report) (synthetic data).

## Quickstart

See it first, on any machine with Python 3.12 or newer (no GPU, no torch; made-up rows, marked
as such). The package is `relia-robotics`; the command and the import are `relia`:

```bash
pip install relia-robotics && relia demo --out relia-demo   # two synthetic runs, a gate verdict, relia-demo/report.html
```

It prints a summary and a gate verdict like this (synthetic data):

```text
- Head to head at baseline: candidate is better than current by 15 points (95% interval +7 to +22 points).
PASS: candidate vs current, 5 cells, family-wise 95%
  ...
  better      baseline: 75% -> 90% (n=200/200), change +5 to +24 points
  ...
  better      brightness 1: 33% -> 65% (n=60/60), change +8 to +51 points
  unsettled   latency 0.5: 88% -> 78% (n=60/60), change -28 to +9 points; ~234 episodes each would settle it
  ...
```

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
relia report runs/act/episodes.jsonl --out report.html --published act=0.83
relia report runs/act/episodes.jsonl --markdown   # paste-ready card for a model card or PR
relia report runs/pick_*/act/episodes.jsonl --combine --out report.html  # one run per cell folder (relia pick)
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

| Module | Job |
|---|---|
| `run.py` | lerobot's own `rollout()` over seeded batches; one row per episode, clips for failures |
| `perturb.py` | stress axes as wrappers at the observation/action boundary; severity 0 is a no-op |
| `stats.py` | Wilson and Newcombe intervals, exact McNemar, episodes needed, verdicts, an anytime-valid paired test |
| `taxonomy.py` | failure labels from reward stages, per task, as data |
| `report.py` | the HTML report, rebuilt from rows alone |
| `gate.py` | CI check: fails only on a clear regression, corrected for many cells |
| `race.py` | runs two policies batch by batch on shared seeds until the paired test decides |
| `setup.py` | records the code, versions, device and batch behind every row |
| `verify.py` | reruns a sample of stored batches and checks every row reproduces |
| `preflight.py` | checks a lerobot-eval command and checkpoint config for known setup traps |
| `race_eval.py` | runs two lerobot-eval commands chunk by chunk until the paired test decides |
| `importer.py` | turns lerobot-eval output or inspect-robots logs into rows |
| `inspect_plugin.py` | the `relia` analyzer for `inspect-robots analyze`, on logs re-scored from their annotations |
| `real.py` | real-robot pairs: a fresh placement per pair, balanced order, a person marks success |
| `pick.py` | several checkpoints on shared seeds; drops each as soon as another clearly beats it |
| `drift.py` | after deployment: an anytime-valid alarm when the success rate drops below its baseline |
| `robot_check.py` | checks a policy's cameras, sizes and joints against the robot before a session |
| `view_check.py` | a live frame vs the training frames: camera shift, tilt, zoom and light on relia's stress scale |
| `so101_sim.py` | a simulated SO-101 with the real follower's names and units, boxes at relia's placements |
| `so101_demo.py` | scripted picks on the simulated SO-101, recorded as a LeRobot dataset |
| `lerobot_robot.py` | drives any lerobot robot (SO-101, or SimRobot for a simulator) with a policy |
| `check.py` | first-run checks: traps such as a VLA without an instruction, and a time estimate |
| `fastsim.py` | simulator speed-ups that leave rows bit-identical (ALOHA: render only the camera used) |
| `review.py` | local page to confirm or relabel failure labels; feeds rule accuracy |

The core (stats, taxonomy, store, report) has no torch dependency; `scripts/gate.sh` runs lint,
format and tests, and CI runs the same script.
`scripts/local-ci.sh [--sim]` runs CI's checks in a clean Linux container (Docker) from a clone
of HEAD; GitHub runs the sim job weekly and by hand ([ADR-006](docs/adr/006-ci-within-the-free-allowance.md)).

## Status

Runs ALOHA (ACT, SmolVLA) and PushT (Diffusion) itself, and judges `lerobot-eval` output from
any benchmark (LIBERO: 2,400 SmolVLA episodes) and inspect-robots logs; results in
`docs/findings.md`. Decisions: `docs/adr/`. Head to head with `lerobot-eval`:
`docs/competitive-benchmark.md`.

## License

MIT. See [LICENSE](LICENSE).

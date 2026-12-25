# relia, for coding agents

relia checks robot-learning setups and says whether one robot policy is really better than another.
This page is for using relia on someone's work. To change relia itself, read
[CONTRIBUTING.md](https://github.com/stock-code/relia/blob/main/CONTRIBUTING.md).

## Install

Python 3.12 or newer. No GPU, no torch.

```bash
uv tool install relia-robotics     # the command is `relia`
```

Without uv: `pip install relia-robotics` in a virtual environment. Live cameras and policy servers
need extras. Name them together, since each install replaces the last:
`uv tool install "relia-robotics[camera,server]"`.

## Pick the command

Ask what the person has, then run the one that fits.

| Job | They have | Run | Exit 1 means |
|---|---|---|---|
| Validate | a dataset (Hub id or folder) | `relia check-demos <dataset> --stats-only --json` | a problem in its metadata |
| Validate | a `lerobot-eval` command | `relia check-eval '<command>' --strict --json` | a known trap (only with `--strict`) |
| Validate | a running policy server | `relia check-server <url> --fps <control rate> --chunk-size <steps played per reply> --obs <observation.json> --json` | too slow, or bad actions |
| Protect | an arm, and a setup saved with `--save-ref` | `relia guard --ref <name> --calibration <file> --capture 0 --json` | the calibration or camera changed |
| Evaluate | results of two policies | `relia compare <a> <b> --json` | not a result, see below |
| Evaluate | the same, as a CI gate | `relia gate <main> <candidate> --json` | the candidate is clearly worse |
| Evaluate | sim and real results per checkpoint | `relia transfer --pair <name>=<sim>:<real> --json` | not a result, see below |

For `check-server`, ask for the robot's control rate and how many steps it plays from each reply:
they set the deadline. Without `--obs`, relia sends a made-up observation, which a real policy
usually rejects.

Results can be `lerobot-eval` output folders, inspect-robots logs, vla-evaluation-harness
recordings, IsaacLab-Arena folders, or CSVs with one row per episode. With nothing to check yet,
`relia demo --out relia-demo` makes a sample report from made-up data.

Every other command, flag and JSON field, one row per situation:
[skills/relia/SKILL.md](https://raw.githubusercontent.com/stock-code/relia/main/skills/relia/SKILL.md).

## Read the result

- **Exit codes:** 0 is a pass, 1 a problem or a regression, 2 bad input or a crash. `relia compare`
  and `relia transfer` exit 0 whatever they find, so read `verdict` and `sentence`, or `pairs`.
- Some older commands exit 1 on bad input too. They print a line starting `relia:` on stderr: that
  is an error, not a finding.
- **`--json`** is for you, **`--markdown`** prints a card to paste into a pull request or model
  card. Use one or the other.

## Report it honestly

- Give each rate as k/n with its 95% interval, and say whether it is sim or a real robot.
- "can't tell yet" is an answer. Report how many more episodes relia asks for, and don't pick a
  winner.
- Pass on what relia says it did not check.
- Results from `relia demo` are made up: say so.

## Stay safe

- Never start anything that moves a robot unless the person asks for it and is next to the robot.
  `relia guard` without a command after `--` only checks. With one, it starts that command.
- `relia race-real` runs a real arm and needs a person there.

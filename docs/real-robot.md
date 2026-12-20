# Comparing two policies on a real robot

`relia race-real` answers "is checkpoint B better than A on my robot?" with as few real episodes
as the answer needs. You reset the scene and say whether each episode succeeded; relia picks
where the object starts, alternates the policies fairly, and stops as soon as the paired test
decides. Design and measured cost: [ADR-005](adr/005-real-robot-pairs.md).

## Before the first session (SO-101)
Use lerobot's own tools; relia drives the arm through lerobot's robot interface.
1. Install with the simulator extra: `uv sync --extra sim`.
2. Find the follower's serial port: `lerobot-find-port` (on a Mac it looks like
   `/dev/tty.usbmodem...`).
3. Calibrate the follower once and give it a name: `lerobot-calibrate
   --robot.type=so101_follower --robot.port=<port> --robot.id=follower`. relia's `--robot-id`
   defaults to `follower`; it must match.
4. Name the cameras exactly as the policy was trained (its config lists `observation.images.*`),
   e.g. `--camera front=0 --camera wrist=1:640x480`. `lerobot-find-cameras opencv` lists the
   indexes. Then check both policies against them; nothing connects:
   `relia check-robot --policy <A> --policy <B> --camera front=0 --camera wrist=1`. It blocks a
   camera the policy expects but won't get (lerobot runs a two-camera policy on one camera
   without complaint) and a policy trained on another robot; it warns on size changes.
   `race-real --robot so101` runs the same check first and stops unless `--force`.
   With the arm at rest, check each camera's view against the training data:
   `relia check-view <training dataset> --camera front --capture 0`. It prints how far the view
   has moved, tilted and zoomed and how bright it is, and warns past a 3% shift, a 3° tilt, a 5%
   zoom or a 20% light change, naming the matching `--axis` and `--severity` (a 6% shift broke a
   policy in finding 11 of [findings](findings.md); a 20° tilt broke all three we raced).
   It first checks the live view is the training scene at all: OpenCV camera indexes change
   between sessions (after the computer sleeps, or when a phone or another camera connects),
   and a wrong index shows another scene whose shift and tilt readings mean nothing. If the
   view matches none of the training first frames it says so and asks you to check the index.
   On the first frames of 10 real SO-101 datasets split in halves, 1 of 90 same-scene frames
   was flagged (95% CI 0.2-6%) and 1371 of 1466 frames of other scenes were (92-95%); a
   dataset whose own first frames differ a lot catches fewer, and when they match each other
   below 0.15 it says the scene was not checked. A wrist camera sees what the arm points at:
   pose the arm as the demos started before the check.
   `race-real --robot so101 --demos <training dataset>` runs the same view check on every
   `--camera` the dataset also has before the arm connects, stops on any warning unless
   `--force`, and records what it measured in the rows (`setup["view"]`). It grabs each
   camera at its `--camera` size (`check-view --capture` at the training frames' size); a
   frame of another shape than the training frames is a warning, since stretching it to fit
   reads as shift and zoom. For a language-conditioned policy (SmolVLA, pi0, pi0.5, X-VLA,
   GR00T) it also stops when the prompt (`--instruction`, else `--task`) is not one of the
   training dataset's task strings, exactly, after collapsing spaces.
   When the arm connects (after you place the first object) it also reads its joints against
   the first frame of every training episode (`observation.state`) and stops, before the
   policy moves it, when a joint sits more than 15° (gripper: 20 of 100) outside where the
   demos start; `--force` warns and goes on.
   The arm returns to that pose after every episode, so a bad start repeats in every try.
   A start with the wrist camera raised toward the room passes the view check (same room) but
   not this one. On two real SO-101 block datasets, leaving each demo out and checking its
   start against the rest flagged 4 of 79 (5%, 95% CI 2-12%).
5. Print the placement sheet at 100% and check its 100 mm bar with a ruler:
   `relia race-real --a A --b B --task "cube into bin" --out runs/cube --sheet sheet.html`.
   Tape it down with the origin dot where you want x = 0, y = 0. Don't move the arm's base or the
   sheet during a session.

## A session
```bash
uv run relia race-real --a <current checkpoint> --b <candidate> --name-a current --name-b candidate \
  --task "cube into bin" --out runs/cube --robot so101 --port <port> --camera front=0 \
  --demos <training dataset> --max 100 --max-s 30 --operator <your name>
```
For each pair relia prints where to put the object ("x 120 mm, y 80 mm, rotated 30°") before
each episode, runs the policy for up to `--max-s` seconds, and asks:
- `y`: it succeeded. `n`: it failed.
- `r`: redo this episode (robot fault, object knocked over before the start, misplaced). Only
  that episode runs again; redos are counted in the rows.

With `--demos`, each episode also records joints the policy commanded past the demos' range
(commands are sent unchanged). If the candidate was trained on other demos, add
`--demos-b <its training dataset>` so its commands are measured against its own range, not the
current checkpoint's; the rows say which dataset each side used (`setup["envelope_demos"]`).
`relia report` (HTML and `--markdown`) shows, per checkpoint, how many episodes left the range
with a 95% interval and the joint that went furthest, and each session's camera check
with any warning passed with `--force`. A run made without `--demos` shows neither.

After each pair it prints both success counts and the evidence against "no difference". It
stops when the evidence reaches 20 (for `--alpha 0.05`), or at `--max` pairs. Stop any time with
Ctrl-C; rerun the same command to continue where you stopped (a half-finished pair runs again).
After you mark each episode (a redo too), relia opens the gripper where the arm is, so the box
drops there, then moves the arm back slowly to where it was at the start of the session. So
within a session every episode, and both policies of a pair, start from the same pose, and you
never reach under a raised arm to free the box: wait for the next placement prompt before
reaching in. However a session ends, the arm goes back the same way before relia lets go:
lerobot turns the motors off on exit, and from a raised pose the arm would drop.
`relia replay-scripted --robot so101` does the same.

The rows go to `runs/cube/<name>/episodes.jsonl`, so `relia compare`, `relia gate` and
`relia report` work on them as on any run.

## How many pairs to expect
From 1,000 simulated sessions per row (fake robot, ADR-005):

| A vs B success | decided | median pairs | 90% of sessions within |
|---|---|---|---|
| 80% vs 40% | 100% | 25 | 51 |
| 90% vs 70% | 99.9% | 61 | 135 |
| 80% vs 60% | 99.2% | 76 | 186 |

With equal policies it wrongly calls one better in at most 5% of sessions (measured 2 to 4%).
Small gaps need many pairs: if you expect less than 15 points of difference, plan for a long
session or several.

## Try it without an arm
- `--robot fake --fake 0.8,0.4`: the whole flow with automatic marks, in seconds. Its report
  and card say the outcomes are made up, and `compare` never reads it as the arm.
- `--robot sim --sim-env aloha --sim-task AlohaTransferCube-v0`: the same driver on lerobot's
  `SimRobot`, which reports success itself. On seeds 1000 to 1002 it gives the same outcomes as
  relia's simulator runner (checked by an opt-in test, `RELIA_SIM_TESTS=1`).

## The same placements in simulation (sim-to-real)
`--robot so101-sim` runs a simulated SO-101 (MuJoCo Menagerie's model, downloaded at a pinned
commit on first use) with the real follower's names and units: joints in degrees, gripper 0 to
100, cameras `front` and `wrist`. relia puts a 4 x 4 x 6 cm box at each placement of the same
schedule (same `--seed`, `--workspace`, `--yaw`), with the sheet's origin 12 cm in front of the
base and 10 cm to the side, and counts success when the box is lifted 5 cm. Run a session there
and one on the real arm with the same seed, and every placement has a sim outcome and a real
outcome: the sim-to-real gap, placement by placement. `relia compare <sim run> <arm run>` pairs them
placement by placement and counts the ones that succeeded only in sim, only on the arm, or in
both. Runs pair only on placements they share, so two sessions with different `--seed` are
compared as independent samples, never matched by episode number.

Both use the same zero convention: the middle of each joint's range (Menagerie's model comes
from `so101_new_calib`; lerobot's degrees mode reads 0 as the middle of the range swept during
`lerobot-calibrate`). They agree only when that sweep reached both stops; a sweep short on one
side moves the real zero by half the shortfall. `relia check-calibration
~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json` bounds the shift
per joint and names the joints to calibrate again. A joint that swept wider than the simulator's
range (a real wrist_flex can reach 205° of the model's 190°) passes with a note: it reached both
stops, so recalibrating can't change it. `relia check-pose` (below) checks every zero on
the arm itself.

Before the arm runs anything fast, check that each joint moves the way the simulator's does:
`relia check-pose --port <port> --out runs/pose`. It moves one joint at a time from the middle of
every range, slowly (the first move, from wherever the arm rests, at most 10 degrees a second;
each turn at least 3 s, no joint more than 3 degrees per step; lerobot's own per-step limit set
to 5), saves the simulator's picture of each pose (left: the
middle, right: the turned joint) and asks whether the arm matches. A joint going the other way,
or stopping more than 5 degrees from its goal, fails the check by name. However it ends (even
on Ctrl-C), the arm goes back slowly to where it started before relia lets go: lerobot turns the
motors off on disconnect, and from a raised pose the arm would drop. Every pose keeps the
gripper at least 5 cm above the table in the simulator (the poses, not the path from where the
arm rests: watch the first move). `--robot so101-sim` rehearses it.

Then check the setup with no policy at all. `relia replay-scripted
--robot so101 --port <port> --seed 2000 --max 20 --out runs/scripted-arm` plans relia's scripted
top-down pick in the simulator for each placement and sends the same joint targets to the arm
(after a 3 s move from wherever the arm is), and you mark each lift. Run the same command with
`--robot so101-sim --out runs/scripted-sim` (it lifts all 20), then `relia compare
runs/scripted-sim/scripted/episodes.jsonl runs/scripted-arm/scripted/episodes.jsonl`. Lifts only
in sim point at the setup: a joint's zero or direction, the sheet's position, or something the
simulator doesn't model (grip friction). A learned policy adds its own gaps on top, so fix these
first.

To train a policy for that scene without an arm, `relia sim-demos --out <dataset dir> --n 100`
records scripted top-down picks (inverse kinematics on the gripper frame, a straight-down
descent, and a box face whose approach doesn't run the arm into itself or the box; 100 of 100
placements succeed on each of seeds 0, 1, 1000 and 2000) as a LeRobot dataset with the follower's names, cameras `front` and `wrist`. Train on
it with `lerobot-train`, and evaluate with a different `--seed` than the demos used, so the
policy is tested on placements it did not see.

Before training on any demos, scripted or teleoperated, run `relia check-demos <dataset dir>`.
It flags two faults that each cost our ACT policy dearly. **Contradictions:** demos whose first
camera frame looks nearly the same but whose actions jump by 90 degrees or more on a joint (half
the travel for the gripper); a policy averages them. Our first teacher's wrist turned up to 310
degrees apart for the same view, and the policy closed its gripper in mid-air (22% success;
68% after making the teacher choose one grip). It averages each demo's five most similar demos,
as such a policy would, and flags a joint when a tenth of the demos sit more than half a jump
from that average. A square box keeps one flip however the teacher chooses its grip (near a
45-degree turn either face will do): all seven of our scripted sets are flagged on the wrist,
and in 300 such demos a policy did 18 points worse than in 100. The share says where demos
disagree, not how much a policy will lose. **Cut-off endings:** demos that stop while the arm
still moves; ours stopped as the box crossed the 5 cm success line, and the policy learned to
lift to about 5 cm and hold it there. It exits 1 when either is found.

### check-demos on public SO-101 teleop data

The faults above were found on scripted demos. To see how often check-demos raises a false alarm
on human teleoperation, we ran it on 12 public SO-101 teleop datasets from the Hugging Face Hub
(Apache-2.0, 963 demos; 3 were LeRobot v2.1 sets read through local v3.0 copies made with
lerobot's converter). A 13th set, also converted from v2.1, could not be read (its video failed
to decode in torchcodec); check-demos exited 2 with the error, as it does for any input it can't
read.

- **Exit 1 (contradictions, or at least half the demos cut off):** on each set's first camera,
  0/12 sets (95% 0–24%); the highest shares were 7/75 and 7/80 demos, under the one-in-ten line.
  On every camera of every set, 1/24 runs (95% 1–20%) exited 1: one set's wrist camera put
  wrist_roll far from its look-alikes in 12/75 demos (95% 9–26%), against 7/75 on the same set's
  top camera. Look-alikes are found by the first frame, so the camera you pick changes which
  demos count as alike; run check-demos on each camera the policy uses.
- **Recording-timer note:** it fired on 2/12 sets, both where every demo that ends moving stops
  at the same length: 9/75 demos (95% 6–21%) at 748 steps (30 s at 25 fps), and 2/50 (95% 1–13%)
  at 599 steps in a set named for a 20 s limit. A set named for a 40 s limit stayed silent: every
  demo reached the ceiling, but none was cut in mid-motion.
- **`--compare` range shift on null data:** splitting each set at random into two halves (20
  splits per set) called a clear shift on 4/240 splits (95% 1–4%).

Not checked: arms other than the SO-101 (bimanual or mobile robots); the datasets' recording
settings, which the Hub sets don't include, so a timer is inferred from demos ending at one
length while still moving; whether a policy trained on these sets would have done better
without the demos check-demos lists.

Training saves several checkpoints, and the last is not always the best. `relia pick --env
so101-sim --policy <ckpt1> --policy <ckpt2> ... --task "pick up the box" --out <dir>` runs them
on the simulated SO-101 on race-real's placement schedule for `--seed`, drops each checkpoint
as soon as another one beats it (the chance of ever dropping one that isn't worse is at most
`--alpha`), and names the survivors: the ones worth time on the arm. Add `--axis latency`
(or any stress axis, with `--severity` 0 to 1) to race them under that stress instead: camera
axes change the sim's images, motor axes its commands (noise in degrees, latency at 30 fps),
`object_shift` moves the box up to 5 cm from its placement. For a remounted camera,
`camera_rotate` tilts the view up to 20 degrees and `camera_zoom` brings it up to 30% closer.
Join axes with `+` to apply them together at one severity, as a bench drifts:
`--axis brightness+camera_shift`. Each so101-sim row says how a failure went (never touched
the box, touched it but never lifted it, lifted it short of 5 cm, or dropped it), so `relia
report` and `relia review` work on these runs; add `--clips failures` to save what the front
camera showed the policy. Every policy gets the same stress on
a placement, and `relia verify` reruns those rows under it. Without `--axis`, pick says its
winner was checked clean only and names the races to run next (camera shift, brightness): on
the simulated SO-101 the clean winner lost on both (findings §11).

## What breaks the guarantee
- Moving the sheet, the arm's base, or a camera mid-session: pairs before and after are no
  longer the same experiment. Start a new `--out`.
- Choosing placements yourself instead of following relia's: the pairs stop being random draws.
- Marking with knowledge of which policy ran is a bias risk. Add `--blind`: relia then says
  "first" or "second" instead of the policy name and hides the per-policy tallies until the
  session ends. The order is random per pair, so "first" says nothing about which policy ran.

## Not checked yet
A real SO-101 session: placement accuracy (target ±5 mm), reset time, drift within a session.

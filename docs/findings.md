# Findings

*ALOHA cube transfer in simulation, M1 Pro, lerobot 0.7.0. Every number is rebuilt from
`runs/*/episodes.jsonl`; reruns of all 1,770 stored ALOHA episodes reproduced them exactly
(2026-11-16) except two camera-noise cells, noted below.*

## 1. ACT holds up to its model card, and fails at the grasp
- 80% success (74–85%, n=200) against a published 83%.
- It reaches the cube in every one of its 39 baseline failures. 20 touch it without lifting,
  12 lift it and drop it before the handover, 7 lift it but never reach the handover.
- The same weights replanning every 50 steps instead of 100: 74% (n=200), and again no failure
  that misses the cube (24 touched only, 14 dropped, 14 lifted without a handover).
- A person reviewed sampled failure clips; scored against today's rules, 32 of 33 agree (97%,
  85–99%), with the 4 that drove rule changes left out.

## 1b. The same holds on a second task: ACT on peg insertion
- 16.5% success (12–22%, n=200) against a published 20.6% (500 episodes): inside the interval.
- It fails at the grasp here too: 81 of 167 failures touch both the peg and the socket and lift
  neither; 49 align them and never insert, 31 align and drop. Only 1 never touches both parts.
  The simulator's own check (one finger per arm) had called 39 of them "never grasped".
- Motor noise breaks it from the smallest severity tested (0 of 40 at 0.25); a policy that is
  right one time in six has little margin to lose.

## 2. Motor noise breaks it gradually, not at a cliff
75% at 0.015 rad, 52% at 0.018 rad (about 1°), 28% at 0.024 rad, 0% from 0.03 rad. Camera
sensor noise and occlusion also break it from severity 0.5 (55% and 60%; the camera-noise cells
were rerun after a refactor changed their random draws, moving severity 0.5 from 38% to 55%). 60% darker images, a 12% camera
shift, 100 ms latency and 5 cm object moves show no clear drop at 40 episodes per cell.

## 3. A 450M-parameter VLA fine-tune is far behind on the same seeds
SmolVLA (`AleksanderWojsz/smolvla_aloha_sim`) succeeds 3 of 50 (6%, 2–16%). Unlike ACT, it often
misses the cube: 17 of its 47 failures never touch it with any part of either arm, 24 touch it
without lifting, 6 drop it. `relia race` settles "is ACT better" after 20 paired episodes.

## 4. "Is the new checkpoint better" usually needs fewer episodes than people run, sometimes far more
- ACT vs a community ACT checkpoint: decided after 20 paired episodes (13 seeds only ACT solved,
  none only the community one).
- ACT vs its replanning variant: undecided at 200 paired episodes, and still undecided by the
  sequential test after a further 600 on fresh seeds (66 vs 44 seeds solved by one only). The
  paired interval on those 600 puts ACT ahead by 4 points (+0 to +7): replanning more often does
  not help, and a 50-episode comparison of these two could easily point the wrong way.

## 5. Evaluation code can quietly change a VLA's result
A wrapper that recorded contact hid the language instruction from lerobot; SmolVLA then got an
empty prompt, went to 0 of 50 and never touched the cube, which looked like a plausible weak
result. ACT, which takes no language, was unaffected, so nothing else flagged it. It was caught
because rows record their setup and reruns are checked row by row (`relia verify`). The same
class of bug is how `lerobot-eval` scores this SmolVLA at 0%: it sends the gym id as the
instruction (ADR-004).

## 6. Every number here reproduces, row for row
Reruns in the stored batches matched the stored episodes exactly: ACT on the cube 1,120 of 1,200
(the other 80 are two camera-noise cells whose random draws a refactor changed; replaced), ACT
with replanning 320 of 320, the motor-noise sweep 200 of 200, SmolVLA 50 of 50 (after the
instruction fix in §5), ACT on insertion 480 of 480, and a sampled batch of Diffusion Policy on PushT 10 of 10,
though that policy samples its actions. `relia verify` repeats this check on any run.

## 7. On real LIBERO output, the shipped SmolVLA setting costs 15 to 22 points, unevenly
`lerobot/smolvla_libero` on all 10 `libero_object` tasks (then `libero_spatial`), run by `lerobot-eval` itself (lerobot
main @ 7910c20) and judged with `relia import`. Only `--policy.n_action_steps` differs, on the
same seeds and init states; this reproduces lerobot #4614 on the whole suite.
The checkpoint shipped 50 steps when this was measured. Its publisher changed that to 10 on 30 Nov
2026 ([Hub commit 1611e7b](https://huggingface.co/lerobot/smolvla_libero/commit/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)),
so the default today is the better setting here; "the shipped 50 steps" below means before that.
- Default 360 px: 10 steps 720/800 (90.0%), the shipped 50 steps 565/800 (70.6%); paired +19
  points (+14 to +25). 180 episodes succeeded only at 10 steps, 25 only at 50. The gate fails it.
- Not even across tasks: with the correction for ten tasks, three are clearly hurt (0, 3, 5;
  task 3: 37/80 vs 69/80), task 4 not at all (65/80 both), and the rest can't be told apart.
- The sequential test decided after 60 of the 800 paired episodes, at every checkpoint of the
  run (200, 400, 600, 800 pairs).
- At 256 px, the size the checkpoint was trained at (lerobot #5185), on seeds 1000-1039 (400
  pairs): the gap holds, +22 points (+16 to +28; 364/400 vs 276/400). Resolution itself moves
  little on the same seeds: +2 (−3 to +6) at 10 steps, −1 (−7 to +5) at 50. #5185's 0/20 vs
  6/20 is not reproduced on this checkpoint.
- A second suite, `libero_spatial`, all 10 tasks at 256 px, seeds 1000-1159 (1600 pairs): 10
  steps 1244/1600 (77.8%), 50 steps 1008/1600 (63.0%); paired +15 points (+11 to +18). 303
  episodes succeeded only at 10 steps, 67 only at 50. The sequential test decided after 160
  pairs, and the gate fails it.
- Again uneven: corrected for ten tasks, four are clearly hurt (1, 4, 8, 9; task 8: 73/160 vs 130/160),
  task 6 is not (151 vs 149), and task 5 fails at both settings (6 vs 8 of 160). That matches
  lerobot #4390, where MuJoCo 3.4 and later stop the bowl seating on the ramekin at reset (these
  runs used 3.8.1, and the first frames look unseated); not checked beyond that.
- These runs repeat starting states: `--seed` doesn't pick LIBERO's (episode i of a task always
  gets starting state i), so every chunk after the first replayed the first one's 20 per task,
  and outcomes repeat on a starting state (60 to 92% gave the same result in every repeat).
  Counted as independent episodes, the intervals were about 1.6x too narrow and claimed five and
  eight clearly hurt tasks; the intervals above count starting states. The sequential stops are
  unaffected: both fell inside the first chunk, where no starting state repeats.

## 8. The trap depends on the model: X-VLA loses nothing to its chunk, everything to control mode
`lerobot/xvla-libero` on all 10 `libero_spatial` tasks, every starting state once (50 per task,
seed 1000, the default 360 px), lerobot main @ 7910c20, judged with `relia import`.
- Executing the whole 30-step chunk, as it ships, costs nothing: 468/500 vs 470/500 at 10
  steps, paired −2 to +3 points over 500 pairs, no task clearly different. The SmolVLA warning
  (finding 7) does not carry over, so `relia check-eval` keeps it SmolVLA-only.
- This is about `lerobot/xvla-libero`: an X-VLA that predicts 7 action numbers needs relative control (finding 21).
- The control mode costs everything: with relative control (the libero env's default),
  0/100 on the first 10 starting states of each task, vs 92/100 on the same ones with absolute
  control, as lerobot's X-VLA docs use. Paired +92 points (+84 to +96); the sequential test
  decided after 10 pairs, and nine of ten tasks are clearly hurt (task 5: 0 vs 5 of 10; see
  finding 7 on #4390). On `libero_object`, same design: 0/100 vs 100/100, all ten tasks
  clearly hurt, decided after 10 pairs. `relia check-eval` now flags it.
- Image size: X-VLA scored 94% at the default 360 px although its config lists 256 px inputs,
  so the #5185 size warning is now SmolVLA-only too.

## 9. A weak policy was a teacher problem: consistent grasps took sim ACT from 22% to 68%
ACT trained on 100 scripted picks on the simulated SO-101 (`relia sim-demos`), raced with
`relia pick --env so101-sim` on 100 placements (seed 1000) the demos never used.
- More data didn't help: 300 demos scored 19-20/100 vs 22/100 for 100 demos (all tied).
  Re-planning more often didn't either: same weights, temporal ensembling 20/100 (tied),
  a new chunk every 10 steps 6/90 (worse, dropped).
- How it missed: in 11 of 19 failures on 25 placements the gripper closed 40-60 mm above the
  box centre and never came down. The scripted teacher gripped whichever box face had the best
  inverse-kinematics fit, so wrist roll at the grasp ranged from -156 to +162 degrees: nearly
  the same box pose mapped to joint targets ~300 degrees apart, and the policy averaged them.
- Fix: the teacher takes the least wrist roll among faces it reaches within 5 mm of the best.
  Same placements, same training (25k steps): **68/100 (58-76%)** vs 22/100 (15-31%); paired,
  16 vs 2 placements where only one succeeded after 30 pairs (p 0.001), and the race dropped
  the old checkpoint. None of the remaining failures close above the box; most close at the
  right height 4-17 mm off sideways.

## 10. The last misses were a two-grip average; a diffusion policy fixes them
The finding-9 teacher trained for 40k steps scores **88/100 (80-93%)** on the same placements.
Its misses cluster where the wrist turns 30-60 degrees at the grasp (6 of 40 there, 1 of 43
below 30). Near a turn of 45 degrees a square box has two equally good grips, and the
teacher's demos split about evenly between them; ACT, trained to regress one action, closed
between the two. No grip rule removes this: the box looks the same every 90 degrees, so any
rule has a flip point somewhere.
- More demos made it worse: 300 demos scored 70/100 (60-78%), with 19 misses in the 30-60
  degree band. 300 demos aimed at the hard placements scored 84/100 (76-90%), tied with 100.
- A diffusion policy (lerobot `diffusion`, 30k steps, images resized to 120x160, no crop or
  image augmentation) on the aimed 300 demos: **97/100 (92-99%)**, 2 misses in the 30-60 degree
  band against 12 for ACT on the same demos (+13 points, 95% interval +6 to +21).
- Against the 100-demo ACT on these placements, the first run's +8 (+0 to +16) was borderline
  (+9, +2 to +17, in the rerun below), so it was re-run on 50 new placements (seed 2000) chosen
  before looking: **49/50 (90-100%) vs 38/50 (63-86%)**, 12 placements won and 1 lost, +22 (+9
  to +36). The race stopped itself at 50 pairs.
- These numbers are from a rerun with the diffusion policy's noise seeded per pair (#92). The
  first run predated that, and the weekly `relia verify` couldn't reproduce its diffusion rows
  bit for bit. It had 96/100 and 50/50, and each count moved by one episode. `relia verify
  --batches 10` on the rerun's diffusion rows: reproduced, 10 of 10 on each. The ACT rows were
  unchanged.
- Placement sets differ in difficulty (the same ACT scores 88% on seed 1000 and 76% on seed
  2000), so compare within a seed only. Full-size images were not tried.

## 11. Under stress, the better policy depends on the axis: diffusion breaks on light and camera moves
The two finding-10 policies (100-demo ACT at 40k steps, diffusion at 30k), raced with
`relia pick --axis <axis> --severity 1` on the first 50 placements of seed 1000, one axis at a
time, with the same stress draw for both on each placement. The race stops early once
one policy clearly wins, so some axes have fewer than 50 pairs.

| Axis (severity 1) | Pairs | ACT | Diffusion | Diffusion − ACT (95%) |
|---|---|---|---|---|
| None | 50 | 43 (74-93%) | 47 (84-98%) | +8 (−5 to +21) |
| 100 ms latency | 50 | 43 (74-93%) | 47 (84-98%) | +8 (−4 to +21) |
| Box moved up to 5 cm | 50 | 42 (71-92%) | 44 (76-94%) | +4 (−9 to +18) |
| Motor noise, 3° | 50 | 24 (35-61%) | 16 (21-46%) | −16 (−34 to +3) |
| Camera sensor noise | 50 | 34 (54-79%) | **46** (81-97%) | **+24** (+9 to +38) |
| Occlusion, 35% square | 40 | 20 (35-65%) | **31** (62-88%) | **+28** (+11 to +42) |
| 60% darker | 20 | **16** (58-92%) | 6 (15-52%) | **−50** (−68 to −22) |
| Camera shifted 12% | 30 | **11** (22-54%) | 1 (1-17%) | **−33** (−51 to −14) |

- Diffusion's open-loop chunks don't make it fragile to lag: 100 ms costs neither policy.
- The clean-sim winner loses on two axes: darker light and a moved camera, where every
  discordant pair went to ACT (10 vs 0 each). It wins on sensor noise and occlusion. A single
  clean success rate would have picked it for a bench whose lighting or camera mount differs
  from training.
- At half severity the camera still breaks it, the light doesn't: with a 6% shift diffusion
  lifts 3/30 against ACT's 20/30 (−57, −74 to −30); at 30% darker both hold (43 vs 45 of 50,
  tied). Diffusion's light cliff is between 30% and 60% darker; its camera cliff is below 6%.
- Motor noise hurts both most of all (about half the successes gone); the policies can't be
  told apart there after 50 pairs.
- Why diffusion is fragile to light and camera moves is not tested here. Both policies saw
  only the simulator's fixed light and camera, with no image augmentation, from the same
  ImageNet ResNet-18; they differ in image size (diffusion's are half) and in how the image
  features are pooled. Training diffusion with lerobot's image augmentation fixes both (finding 12).

## 12. Image augmentation fixes diffusion's light and camera breaks, inside the range it trained on
The finding-11 diffusion policy trained again with lerobot's image augmentation and nothing else
changed (same 100 demos, 30k steps): up to 3 of 6 transforms per sample, brightness ×0.4 to
×1.3, a shift of up to 12% of the width and 5% of the height with up to 5° of rotation, plus
contrast, saturation, hue and sharpness jitter. The tested stress lies inside that range (a 60%
darker image is ×0.4, a 12% shift is the widest), so this shows the fix for the moves it saw in
training, not beyond them. Three policies raced with `relia pick` on the first 50 placements of
seed 1000, the same stress draw for all three on each placement. These are new races, not
paired with finding 11's rows (the stress draw changed to one per pair since).

| Stress | Pairs | ACT | Diffusion | Augmented | Augmented − ACT (95%) | Augmented − diffusion (95%) |
|---|---|---|---|---|---|---|
| None | 50 | 43 (74-93%) | 48 (87-99%) | 48 (87-99%) | +10 (−1 to +22) | 0 (−9 to +9) |
| 30% darker | 50 | 45 (79-96%) | 43 (74-93%) | 48 (87-99%) | +6 (−5 to +17) | +10 (0 to +21) |
| 60% darker | 50 | 42 (71-92%) | 6 of 20 | **48** (87-99%) | +12 (0 to +25) | **+70** (+43 to +85), 20 pairs |
| Camera shifted 6% | 50 | 38 (63-86%) | 0 of 10 | **47** (84-98%) | +18 (+3 to +33) | **+100** (+61 to +100), 10 pairs |
| Camera shifted 12% | 20 | 5 (11-47%) | 0 of 20 | **18** (70-97%) | **+65** (+33 to +82) | **+90** (+64 to +97) |

- Augmentation costs nothing clean (48 vs 48) and removes both of finding 11's breaks: with a
  12% shift the augmented policy lifts 18 of 20 where the original lifts none.
- Against ACT, which trained without augmentation, the clear win is the 12% shift, where ACT
  keeps only 5 of 20. At 6% shifted and 60% darker the augmented policy leads by 12 to 18
  points, but pick's test (below) didn't call those.
- `relia pick` stops a policy as soon as another clearly beats it, so the original diffusion
  has fewer pairs where it lost fast. Intervals in the table are fixed-sample intervals over the
  pairs run; pick's own sequential test, which allows for stopping early, called only the
  bold ones; it left the 6% shift and 60% darker rows against ACT and the 30% darker row
  against diffusion tied.
- Not tested: stress beyond the augmentation range (darker than ×0.4, shifts past 12%,
  rotation, zoom), ACT with augmentation, and other axes for the augmented policy.

## 13. Past its training range, augmentation carries to a 10° tilt but not 20°, and a closer camera costs every policy
The three finding-12 policies (ACT, diffusion, diffusion trained with image augmentation) raced
with `relia pick` on two new camera axes for a remounted camera: `camera_rotate` (the view tilted
20° at severity 1, either way) and `camera_zoom` (the view magnified 1.3x at severity 1). Same
setup as finding 12: the first 50 placements of seed 1000, the same stress draw for all three
on each placement. The augmentation covered ±5° of rotation and no zoom, so both axes go past
it. Clean, all three lifted 43-48 of 50 (finding 12).

| Stress | ACT | Diffusion | Augmented | Augmented − ACT (95%) | Augmented − diffusion (95%) |
|---|---|---|---|---|---|
| Tilted 10° | 4/20 (8-42%) | 6/20 (15-52%) | **19/20** (76-99%) | **+75** (+46 to +88) | **+65** (+36 to +81) |
| Tilted 15° | 6/40 (7-29%) | 1/20 (1-24%) | **24/40** (45-74%) | **+45** (+24 to +61), 40 pairs | **+50** (+22 to +70), 20 pairs |
| Tilted 20° | 7/50 (7-26%) | 0/40 (0-9%) | 12/50 (14-37%) | +10 (−7 to +27) | **+25** (+11 to +40), 40 pairs |
| 15% closer | 13/50 (16-40%) | 28/50 (42-69%) | 28/50 (42-69%) | **+30** (+14 to +44) | 0 (−15 to +15) |
| 30% closer | 3/40 (3-20%) | 21/50 (29-56%) | 17/50 (22-48%) | **+27** (+12 to +42), 40 pairs | −8 (−19 to +3) |

- A 20° tilt is the first stress in findings 12-13 that broke all three policies. At 10°,
  twice the augmented range, the augmented policy still lifts 19 of 20 while the other two fall
  to 4-6 of 20. At 20° the augmented policy keeps 12 of 50, ACT 7, plain diffusion none.
  Augmentation carries partly past its range, not all the way.
- Between the two, at 15° (added 6 Dec), the augmented policy lifts 24 of 40: it slides from 19
  of 20 at 10° through 24 of 40 to 12 of 50 at 20°, a slope rather than a cliff. Its 16 misses
  at 15° nearly all reach the box and close without lifting it (15; one lifted and dropped it),
  while ACT and plain diffusion also miss without touching the box (14 of 34 and 5 of 19). Same
  placements and stress draw as the other rows; run on later code that labels failure stages.
  `relia verify --batches 10` on the three 15° row sets: reproduced, 10 of 10 each. Labels
  spot-checked by a model on clips of 5 augmented misses (not a human review).
- A closer camera costs every policy, and augmentation doesn't help: it never saw zoom, and the
  two diffusion policies are tied at both severities (28 vs 28, then 17 vs 21). ACT breaks
  first (13 of 50 at 15% closer, 3 of 40 at 30%).
- So the survival envelope is per axis: training on shifts and light fixed those (finding 12)
  and carried to a 10° tilt (only partly to 20°), but not to zoom. Before a real session,
  `relia check-view` now measures tilt and zoom against the training frames and names the
  matching race.
- `relia pick` stops a policy once another clearly beats it, so some rows have 20 or 40 pairs.
  Intervals here are fixed-sample intervals over the pairs run, paired on the placements both
  policies share; pick's own sequential test, which allows for stopping early, called every bold
  difference and left the rest tied (the 20° row against ACT, and the two diffusion policies
  under zoom).
- Not tested: tilts other than 10°, 15° and 20°, a camera further away, perspective changes (the
  camera moved, not just turned or brought closer), zoom in the augmentation, and ACT with
  augmentation. Failure stages for the original rows weren't recorded (those races ran on code
  from before so101-sim labelled failures); the 15° rows have them.

## 14. Light and camera drifting together: augmentation holds, and failure labels show how the others miss
The same three policies under two stresses at once, `--axis brightness+camera_shift` (#109):
at severity 1 the image is 60% darker and shifted 12% sideways, at 0.5 30% darker and 6%. Both
stay inside the augmented policy's training range, so this asks whether surviving each one
alone carries over to both together. Seed 1000, first 50 placements, the same draw for all
three, failure stages and clips recorded (#110, #111).

| Stress | ACT | Diffusion | Augmented | Augmented − ACT (95%) | Augmented − diffusion (95%) |
|---|---|---|---|---|---|
| 30% darker + 6% shift | 37/50 (60-84%) | 3/20 (5-36%) | **47/50** (84-98%) | +20 (+5 to +35) | **+80** (+52 to +91), 20 pairs |
| 60% darker + 12% shift | 6/20 (15-52%) | 1/20 (1-24%) | **18/20** (70-97%) | **+60** (+28 to +78) | **+85** (+58 to +93) |

- Augmentation that covers each stress covers them together: 47 of 50 and 18 of 20, about its
  single-axis scores (finding 12). Plain diffusion lifts 3 of 20 at half severity, but a 6%
  shift alone already broke it (findings 11, 12), so this row adds nothing for that policy.
- How they fail (relia's so101-sim stages): plain diffusion at full severity never touched the
  box in 9 of 19 misses and touched it without lifting in 10; ACT touched without lifting in 13
  of 14. No policy lifted the box 2 cm and lost it. The augmented policy's few misses (2, then
  3) all touched the box and didn't lift it. One clip per label from plain diffusion at full
  severity was checked by eye (by the model that wrote this, not a person): "never touched"
  shows the arm reaching well away from the box, "touched" the box knocked 2 cm without a lift.
  A first run counted a lift at 1 cm and labelled three of these misses "dropped"; its clip
  showed a box tipped against the gripper (balanced on a corner its centre rises 1.1 cm). The
  line is now 2 cm and these rows are from a rerun with it (outcomes and steps identical).
- pick's sequential test called the bold differences; it left ACT and the augmented policy tied
  at half severity (fixed-sample interval +5 to +35).
- Not tested: other pairs of axes (tilt or zoom with light), three axes at once, different
  severities per axis.

## 15. Demos that grip the box two ways cost ACT 19 points; check-demos flags both datasets
`relia sim-demos --other-grip 0.3` (#129) records the default 100 so101-sim demos (seed 7), except
that each attempt grips the box by the face 90° from the usual one with probability 0.3 (seeded).
Failed attempts are skipped, and **37 of the 100 kept demos** took the other grip (counted by
rerunning the recording with #140; its actions match the stored dataset exactly). Everything else stays
the same, so the default draw reproduces the original dataset exactly, row for row. ACT was
trained on each dataset with the same config (40k steps, batch 8, seed 1000, chunk 100). The
two policies then raced on the same placements: `relia pick`, seed 1000, no stress.

| Demos | ACT success | 95% interval | Misses that touched the box and never lifted it |
|---|---|---|---|
| default (one grip) | **69/80** (86%) | 77-92% | 11 of 11 |
| 37/100 other grip | 54/80 (68%) | 57-77% | 25 of 26 |

- Paired on the 80 placements both runs share, the one-grip policy is better by **19 points
  (+7 to +30)**. pick's sequential test stopped at 80 pairs. The one-grip score matches its
  earlier 88 of 100.
- How it fails: the extra misses are almost all the same kind, a gripper that reaches the box
  and closes without holding it. That fits an action averaged between two grips.
- `relia check-demos` flags `wrist_roll.pos` on **both** datasets: 45% of demos are far from
  their look-alikes with two grips, and 29% with one. The share moves the right way, but the
  yes/no flag can't tell an 86% dataset from a 68% one. The one-grip demos already vary their
  wrist roll by up to 196 (degrees, in this sim), and that alone trips the check. Lowering the
  threshold would only flag more, so the share is the number to compare between two datasets of
  the same task. `check-demos <two grips> --compare <one grip>` (#138) gives `wrist_roll.pos`
  45/100 -> 29/100, -16 points (-29 to -3), and every other joint 0/100 on both.
- Which demos it lists (#144) is a weaker signal than the share. `sim-demos` records which
  episodes took the other grip (`relia_grips.json`, #149). Of the 45 demos listed on
  `wrist_roll.pos`, 22 took it: precision 22/45 (35-63%). Of the 37 that took it, 22 were
  listed: recall 22/37 (43-73%). The rest of the list are one-grip demos far from their
  look-alikes for other reasons (the teacher's roll follows box yaw). So the list is where to
  look first, not what to delete, and check-demos says so wherever it shows one.
- For scale, the same check on six public SO-101 teleop datasets (50 to 155 human demos each)
  finds no joint above 4/155 (1-6%). The scripted teacher's grasp roll follows each box's random
  yaw (and switches face near the edge of reach), so its one-grip set already sits at 29/100;
  these human sets vary less. Not checked: whether their objects or placements vary as much.
- `relia verify --batches 10` on the two-grip rows: reproduced, 10 of 10 rerun episodes matched exactly.
- Not tested: other shares than 37%; a second training seed for either policy; diffusion, which
  can commit to one of several grips; stress; a real arm. Whether the one-grip dataset's 29% flag
  also costs ACT points is unknown, since there is no zero-variation dataset to compare against.

## 16. On the other four stress axes, augmentation leaves no clear winner after 100 pairs; run longer, two settle
Finding 12 left the augmented diffusion policy untested on the other axes. It raced the
finding-10 ACT policy on the four that remain, at severity 1, with `relia pick` on the placements
of seed 1000 and the same stress draw for both on each placement: 50 pairs per axis first, then
100 for the three axes where augmentation was ahead (the first 50 rerun as part of them).

| Axis (severity 1) | Pairs | ACT | Augmented | Augmented − ACT (95%) | Only aug / only ACT lifted |
|---|---|---|---|---|---|
| Motor noise, 3° | 50 | 23 (33-60%) | 22 (31-58%) | −2 (−22 to +18) | 13 / 14 |
| Occlusion, 35% square | 100 | 45 (36-55%) | 58 (48-67%) | +13 (−0.1 to +26) | 29 / 16 |
| Box moved up to 5 cm | 100 | 75 (66-82%) | 84 (76-90%) | +9 (−0.1 to +18) | 15 / 6 |
| 100 ms latency | 100 | 88 (80-93%) | 96 (90-98%) | +8 (+0.3 to +16) | 11 / 3 |
| Box moved up to 5 cm, extended | 180 | 129 (65-78%) | **149** (77-88%) | **+11** (+4 to +18) | 31 / 11 |
| Occlusion, extended | 200 | 98 (42-56%) | 116 (51-65%) | +9 (+0.5 to +17) | 47 / 29 |
| 100 ms latency, extended | 140 | 119 (78-90%) | **134** (91-98%) | **+11** (+4 to +18) | 20 / 5 |

- At 100 pairs none of the four is settled (run longer, latency settled at 140 and box shifts
  at 180; occlusion still hadn't at 200, below). Augmentation leads on occlusion, box shifts and
  latency by 8 to 13 points, and each lead is about where a 100-pair race can first see it: the exact paired
  test gives p = 0.07, 0.08 and 0.06. pick's sequential test, which allows for looking at 50
  pairs and then again at 100, calls none of them (evidence 1.2, 1.8 and 3.0 against the 20 it
  needs). Latency's interval only just clears zero, and only before allowing for that second
  look, so at 100 pairs it is not a result.
- Motor noise hurts both policies equally: about half the successes gone, 27 of 50 placements
  split one way or the other. Augmenting images can't help with noise in the motors, and it doesn't.
- The 100-pair races were extended because augmentation led at 50. Motor noise, where it didn't,
  was not extended. Run longer still (below), latency and box shifts settled for the augmented
  weights and occlusion didn't.
- `relia compare` printed the occlusion interval with the wrong sign while running this (B−A under
  "A leads"); fixed in #179.
- Latency, extended (6 Dec): rerun with a 200-pair budget, the race settled at 140. pick's
  sequential test, which allows for looking as often as it likes, called it (evidence 24 against
  the 20 it needs): augmented 134/140 (96%) vs ACT 119/140 (85%), +11 points (+4 to +18),
  exact paired p = 0.004. Its first 100 pairs reproduce the 100-pair race exactly (200 of 200
  episodes). So under 100 ms of latency these augmented weights beat these ACT weights (one
  training seed each, so not yet a claim about augmentation; see finding 17).
  `relia verify --batches 10` on the 140-pair rows: reproduced,
  10 of 10 each.
- Occlusion, extended (6 Dec): run to its 200-pair budget, pick's sequential test still didn't
  call it, and the lead shrank from 13 to 9 points: augmented 116/200 vs ACT 98/200, exact
  paired p = 0.050. The fixed-sample interval only just clears zero and doesn't allow for
  looking as the race went, so it is still not a result. First 100 pairs reproduce the
  100-pair race exactly (200 of 200 episodes); `relia verify --batches 10` on the 200-pair
  rows: reproduced, 10 of 10 each.
- Box shift, extended (6 Dec): with a 200-pair budget it settled at 180 (evidence 24):
  augmented 149/180 (83%) vs ACT 129/180 (72%), +11 points (+4 to +18), exact paired p =
  0.003. As for latency, that is these augmented weights against these ACT weights, one training
  seed each (finding 17). First 100 pairs reproduce the 100-pair race exactly (200 of 200);
  `relia verify --batches 10` on the 180-pair rows: reproduced, 10 of 10 each.
- Reruns: the first 50 placements of each 100-pair race reproduce the 50-pair races exactly, 300
  of 300 episodes. `relia verify --batches 10` on the 50-pair latency rows: reproduced, 10 of 10.
- A second ACT training seed (8 Dec): finding 10's ACT recipe retrained with only lerobot's
  seed changed (2000 instead of 1000), raced against the same augmented weights on the same
  placements, 200-pair budget each.

  | Axis (severity 1) | Pairs | ACT seed 2000 | Augmented | Augmented − ACT (95%) | Only aug / only ACT lifted |
  |---|---|---|---|---|---|
  | 100 ms latency | 170 | 147 (81-91%) | **164** (93-98%) | **+10** (+4 to +16) | 23 / 6 |
  | Box moved up to 5 cm | 200 | 150 (69-80%) | 165 (77-87%) | +7 (+1 to +14) | 29 / 14 |

  Latency settled again (evidence 38 against the 20 pick needs, exact paired p = 0.002), so
  under 100 ms of latency the augmented weights beat both ACT seeds. Box shift did not settle
  at 200 (evidence 2.6); the fixed-sample interval clears zero but doesn't allow for looking as
  the race went, so against the second seed it is not a result. On the placements both ACT
  seeds ran, the two seeds scored almost the same: latency 119 vs 120 of 140 (+1, −7 to +8),
  box shift 129 vs 133 of 180 (+2, −3 to +8). The augmented rows reproduce the earlier races
  exactly (140 of 140 latency, 180 of 180 box shift).
  `relia verify --batches 10` on all four new row sets: reproduced, 10 of 10 each, on code
  newer than the races ran on.
- Not tested: severities other than 1; light and camera together with these axes; a second
  training seed for the augmented policy (one seed, so the lead is for these weights against
  two ACT seeds, not yet for augmentation); augmenting ACT.

## 17. Changing only the training seed moved ACT 17 points, and flipped a data comparison
Finding 15's two-grip dataset (37/100 demos with the other grip) trained ACT twice with the same
config (40k steps, batch 8, chunk 100), changing only lerobot's training seed: 1000 (finding
15's policy) and 2000. A second dataset, the same demos with 45 picked at random removed, was
trained at both seeds too. Every race is `relia pick` on the same placements (seed 1000), no
stress.

| Race | A | B | B − A (95%) | Only A / only B lifted |
|---|---|---|---|---|
| Same data, seed 1000 vs 2000 | 76/110 (60-77%) | **95/110** (79-92%) | **+17** (+8 to +27) | 6 / 25 |
| Seed 1000: full vs 45 removed | 76/110 (60-77%) | **92/110** (76-89%) | **+15** (+5 to +24) | 6 / 22 |
| Seed 2000: full vs 45 removed | **95/110** (79-92%) | 79/110 (63-79%) | **−15** (−23 to −6) | 21 / 5 |

- The training seed alone moved the same recipe on the same data by 17 points, and pick's
  sequential test called it (evidence 91 against the 20 it needs; stopped at 110 pairs).
- That is as large as the data change. At seed 1000, removing 45 random demos looked like a
  clear win (+15, evidence 25); at seed 2000 the same comparison went the other way (−15,
  evidence 38). Each race is a fair test of the two weight files it ran, and neither says
  anything about the data: no data effect is shown, at one data size and two seeds per side.
- So a paired gap between two checkpoints bounds the rollouts, not the training. A claim about
  data or a recipe needs at least two training seeds per side that agree. `relia report` now
  says that a comparison uses one trained checkpoint per run, so training-seed variation is not
  checked.
- `relia verify --batches 10` on all five row sets behind the table: reproduced, 10 of 10
  rerun episodes each (50 of 50).
- The spread depends on the recipe and data. Finding 10's 100-demo ACT, retrained
  at seed 2000, scored 173/200 (81-91%) against seed 1000's 167/200
  (78-88%) on the same placements, no stress: +3 (−3 to +9), only seed 1000 lifted 14 and only seed 2000
  lifted 20, no difference shown. Under latency and box shifts the two seeds also tied (finding 16). One
  dataset moved 17 points with the seed and another didn't move a clear amount, so the seed
  spread has to be measured for each recipe, not assumed.
  `relia verify --batches 10` on both row sets: reproduced, 10 of 10 each.
- Not tested: more than two seeds per side (so how wide the seed spread is, beyond these two);
  diffusion or VLA policies, which may vary less or more; stress other than latency and box
  shifts (finding 16); a real arm.

## 18. Half of public LeRobot datasets with readable stats store a camera std that can't be right
On 24 December 2026 (UTC) the Hugging Face Hub listed 90,796 public datasets tagged `LeRobot`. We ran
`relia check-demos --stats-only` on 500 of them: the 250 most downloaded in the last 30 days, and
250 drawn at random from the rest (seed 0). Only the random 250 say anything about the Hub as a
whole. The script is `scripts/audit_hub_sample.py`; the counts, the 500 ids and the commit each was
read at are in `docs/hub-dataset-audit.json`. These are the counts of relia 0.1.8, which could not
read v2.1 stats and checked names on every column; a later relia reads the v2.1 datasets too
(finding 20), so its totals differ.

| | Random 250 | Most downloaded 250 |
|---|---|---|
| Stats could be read | 170 | 105 |
| LeRobot v2.1, no `meta/stats.json` (it keeps per-episode stats) | 52 | 67 |
| v3.0 or v2.0, no `meta/stats.json` | 23 | 0 |
| No `meta/info.json` | 3 | 18 |
| Gated | 2 | 60 |

Among the datasets whose stats could be read (a dataset can be in several rows):

| Found | Random (n=170) | Most downloaded (n=105) |
|---|---|---|
| **Camera std that can't be right** | **84 (49%, 42-57%)** | 11 (10%, 6-18%) |
| Any camera stats problem (also missing or blank) | 84 (49%, 42-57%) | 21 (20%, 14-29%) |
| State or action normalization problem | 18 (11%, 7-16%) | 27 (26%, 18-35%) |
| Action joint that never moves (fine if it should stay still) | 15 (9%, 5-14%) | 7 (7%, 3-13%) |
| Feature names that don't match the values | 11 (6%, 4-11%) | 10 (10%, 5-17%) |

- **Where the camera stds come from.** lerobot 0.4.0 to 0.5.1 squared `uint8` pixels without
  widening them, so the variance overflowed and the std came out at or near 0. lerobot #3697 fixed
  the code (first released in 0.6.0, 6 July 2026), but not the files already written. Of the random
  datasets uploaded before that release, 60 of 80 have it (75%, 65-83%); of those uploaded since, 24
  of 90 (27%, 19-37%). We don't know which lerobot version wrote each file.
- **Why it can't be right.** A tenth of the pixels lie below q10 and a tenth above q90, so the std is
  at least 0.22 of the distance between them. relia flags a camera only below 0.05, because lerobot
  0.7.0 stores the lowest q10 and highest q90 of any episode, which can stretch that distance. A
  correct std could still fall below 0.05 for a nearly uniform image with an odd episode or two; we
  didn't see one in the cameras we decoded.
- **Checked against the video.** For four flagged datasets we decoded one camera and computed the
  std: 0.16 to 0.27 where the files say 0.003 or less. For one unflagged dataset the file and the
  video agree to 0.002. One of the four is
  [allenai/eval_molmoact_cup_stacking_in-distribution](https://reliarobotics.com/audit/?dataset=allenai/eval_molmoact_cup_stacking_in-distribution):
  0.17, 0.17, 0.19 in the video, 0.003, 0.002, 0.002 in the file.
- **When it matters.** By default `lerobot-train` replaces every camera's stats with ImageNet's, so
  most training runs never see these numbers. They matter with `--dataset.use_imagenet_stats=false`
  and a policy that normalizes images by mean and std (in lerobot 0.7.0: ACT, diffusion, multi-task
  DiT and the Gaussian actor), or in your own code that reads `stats.json`.
- **How to fix a file.** In lerobot 0.7.0, `lerobot-edit-dataset --operation.type recompute_stats`
  leaves cameras as they were, even with `--operation.skip_image_video false`. `python -m
  lerobot.scripts.augment_dataset_quantile_stats --repo-id=<owner/name> --overwrite` recomputes
  them, and always pushes the result to the Hub. We ran its computation on a local copy of one
  flagged dataset: the stds matched the video.
- **It repeats.** A second draw of 500 at random (seed 1): 179 of the 341 with readable stats
  have an impossible camera std (52%, 47-58%).
- **The first run was wrong.** Before reading the flagged datasets by hand, relia also flagged
  columns lerobot never normalizes (rewards, success flags, object colors, camera poses), padding,
  and features with rows and columns, and it caught only 14 of the 84 camera stds, calling
  those cameras blank. Those checks are fixed
  and tested, and every number here is from the fixed version.

Other examples: a state joint that never moves in
[lerobot/tokyo_u_lsmo](https://reliarobotics.com/audit/?dataset=lerobot/tokyo_u_lsmo) (lerobot #5289),
cameras with no stats in [yaak-ai/L2D](https://reliarobotics.com/audit/?dataset=yaak-ai/L2D), an
integer feature in
[zhiyundeng/AirLock-WACV2026](https://reliarobotics.com/audit/?dataset=zhiyundeng/AirLock-WACV2026)
(lerobot #5852), and a clean one,
[lerobot/svla_so101_pickplace](https://reliarobotics.com/audit/?dataset=lerobot/svla_so101_pickplace).

Not checked: the videos and episodes themselves, beyond the five cameras above; whether any policy
was trained on these stats or did worse for it; datasets without the `LeRobot` tag; gated ones; and
the 75 random datasets with no `stats.json`.

## 19. The plain LIBERO eval command hits a known trap, with no error, on about one public LIBERO checkpoint in seven
On 24 December 2026 (UTC) the Hugging Face Hub listed 33,838 public models tagged `lerobot`. We read the
`config.json` of 400: the 100 most downloaded, 100 drawn at random from the rest, and 200 more drawn at
random from the models whose card names a simulated benchmark dataset (LIBERO, PushT, ALOHA sim or
Meta-World; 1,677 models). The counts come from the configs alone, without weights. The script is
`scripts/audit_hub_checkpoints.py`; the counts, ids and commits are in `docs/hub-checkpoint-audit.json`.
Of the 400, 376 had a policy config we could read; 10 had no `config.json`, 7 were gated and 7 held
another kind of config.

What happens with nothing but `lerobot-eval --policy.path=<id> --env.type=libero`, judged for lerobot
0.7.1, on the 118 LIBERO checkpoints of that last group:

| LIBERO checkpoints (n=118) | |
|---|---|
| lerobot stops with an error first | 74 (63%, 54-71%) |
| **It runs and prints a number, with a known trap** | **17 (14%, 9-22%)** |
| It runs, with no trap relia knows | 27 (23%, 16-31%) |

- **Corrected on 25 December 2026.** We first published 25 with a trap (21%), 31 that stop and 62 with
  no trap. The script checked camera names and state sizes, and missed that lerobot also refuses a
  policy type or a config field it doesn't have. Found when two of the 25 were run and stopped.
- **Why the 74 stop:** 29 are policy types lerobot 0.7.1 doesn't have and 26 use config fields it
  doesn't have (both usual for someone's own fork), 17 ask for cameras or a state size the env doesn't
  give, 1 is GR00T N1.5, which lerobot removed, and 1 has a tokenizer with custom code.
- **Of the 44 that run, 17 hit a trap (39%, 26-53%).** All 17 are SmolVLA.
- **The silent traps** (a checkpoint can have two): SmolVLA trained on 256x256 images while the env
  renders 360x360, 17 (lerobot #5185); SmolVLA playing its whole 50-step chunk, 12 (#4614).
- **What they cost:** on two of these 17, 24 points on one and too close to tell on the other (finding 21).
  Before that it was measured on other checkpoints. The whole chunk cost
  `lerobot/smolvla_libero` 19 points on libero_object (finding 7), and X-VLA scored 0/100 without
  absolute control (finding 8). The image size is less clear: 0/20 against 6/20 on one checkpoint, 2
  points or less over 400 paired episodes on another.
- **Every SmolVLA checkpoint for LIBERO was affected**: all 38 were trained on 256x256 images. The plain
  command stops on 21 and runs into a trap on the other 17.
- **No known trap on PushT or ALOHA:** 0 of 61 (0-6%) and 0 of 13 (0-23%). lerobot stops on 6 and 3 of
  them. relia knows fewer traps there, so this says less than it seems to.
- **It repeats.** A second draw of 500 on 25 December (seed 1) had 316 readable LIBERO checkpoints: 57 run
  with a known trap (18%, 14-23%) and 191 stop with an error (60%, 55-66%).
- **In the configs themselves**, whatever they are evaluated on: 78 of the 92 readable random
  checkpoints play their whole action chunk before looking again (85%, 76-91%). That is lerobot's
  default and not always a loss: X-VLA lost nothing to it (finding 8).
- **Checked against lerobot.** lerobot 0.7.1 itself read all 118 LIBERO configs and ran its
  `validate_checkpoint` on them: it agrees with the script on 117, and stops on the other one later,
  for the tokenizer code. For the other simulators only the reading of the config was checked.
- **relia's own advice was wrong on 11 of these.** Eight checkpoints declare images height first, and
  relia called them "256x3" and told people to render that. Three play an 8-step chunk, and relia told
  them to play 10. Both are fixed and tested, and the numbers here are from the fixed version.

Try it: [lerobot/smolvla_libero](https://reliarobotics.com/preflight/?cmd=lerobot-eval%20--policy.path%3Dlerobot%2Fsmolvla_libero%20--env.type%3Dlibero) (stops: camera names),
[HuggingFaceVLA/smolvla_libero](https://reliarobotics.com/preflight/?cmd=lerobot-eval%20--policy.path%3DHuggingFaceVLA%2Fsmolvla_libero%20--env.type%3Dlibero) (runs, image size), [lerobot/xvla-libero](https://reliarobotics.com/preflight/?cmd=lerobot-eval%20--policy.path%3Dlerobot%2Fxvla-libero%20--env.type%3Dlibero) (runs, control
mode), and [lerobot/pi05_libero_finetuned_v044](https://reliarobotics.com/preflight/?cmd=lerobot-eval%20--policy.path%3Dlerobot%2Fpi05_libero_finetuned_v044%20--env.type%3Dlibero) (no known trap).

Not checked: what it costs beyond the two we ran (finding 21); whether the weights of the 44 load,
since "it runs" is judged from the config; what their authors ran, which may well have had the right
flags; models without the tag or whose card names no dataset; RoboCasa, and Meta-World beyond one
checkpoint.

## 20. About half of public GR00T datasets with readable stats have an action dimension that never or barely moves, and most of relia's GR00T state warnings were wrong
On 24 December 2026 (UTC) we ran `relia check-demos --stats-only` on two random samples of the
Hugging Face Hub (seed 0). The first is 1,500 of the 90,856 public datasets tagged `LeRobot`; 336
of them are v2.1, the format Isaac-GR00T trains on (22%, 20-25%). The second is 400 of the 1,005
public datasets with "gr00t" or "groot" in their name or tags; 134 of them have GR00T's
`meta/modality.json`. The script is `scripts/audit_hub_v21_groot.py`; the counts, ids and commits
are in `docs/hub-v21-groot-audit.json`. Every dataset drawn is accounted for there.

| | LeRobot v2.1 (n=336) | GR00T layout (n=134) |
|---|---|---|
| Stats could be read | 328 (98%, 95-99%) | 112 (84%, 76-89%) |
| No stats file of either kind | 7 | 17 |
| Gated | not counted: version unknown | 4 |
| Broken `episodes_stats.jsonl` | 1 | 1 |

Among the datasets whose stats could be read (a dataset can be in several rows):

| Found | LeRobot v2.1 (n=328) | GR00T (n=112) |
|---|---|---|
| Action dimension that never or barely moves (fine if it should stay still) | 52 (16%, 12-20%) | 55 (49%, 40-58%) |
| State dimension that never (GR00T: barely) moves | 58 (18%, 14-22%) | 10 (9%, 5-16%) |
| Motion hidden by equal, or nearly equal, 1st and 99th percentiles | not stored in v2.1 | 4 (4%, 1-9%) |
| Feature names that don't match the values | 15 (5%, 3-7%) | not checked |
| Anything | 82 (25%, 21-30%) | 59 (53%, 44-62%) |

- **What a still action means.** The policy can't move that dimension, whatever it learned. For
  a humanoid whose legs were not used that is right; for a joint you expect to move it is not. In
  51 of the 55 GR00T datasets at least one such dimension is exactly constant.
- **relia was wrong about GR00T, and this audit found it.** relia 0.1.8 said a state that never
  moves makes "any small move huge at inference". GR00T never divides by a zero range: N1, N1.5,
  N1.6 and N1.7 all give the model a fixed value for such a dimension. We ran GR00T's own min/max
  function on the 3,043 constant dimensions in these files, moved by up to 1.0: it returned 0 every
  time. Of the 93 sampled datasets with a GR00T `stats.json`, 0.1.8 warned about a state in 46; 33
  of those warnings were wrong. lerobot and OpenPI do divide by almost nothing there (1e-8 and
  1e-6), so for them the warning stands.
- **relia could not read v2.1 at all.** v2.1 keeps each episode's stats in
  `meta/episodes_stats.jsonl` and has no `meta/stats.json`, so 0.1.8 read 6 of the 336. relia now
  combines the episodes as lerobot's own v2.1 to v3.0 converter does. On the 399 such files we
  downloaded, the result matched lerobot 0.7.0's `aggregate_stats`.
- **Two smaller fixes.** Joint names nested one list deeper, as Unitree's converter writes them, no
  longer count as missing, and names are checked only on the columns lerobot uses.
- **It repeats.** A second draw (seed 1): 60 of 308 v2.1 datasets (19%, 15-24%) and 56 of 107 GR00T
  datasets (52%, 43-62%) have such an action. The GR00T list is short, so the two draws share many
  datasets.
- **The datasets are not independent.** The 112 GR00T datasets come from 51 owners, and 25 of those
  owners have at least one finding, so the interval for GR00T is wider than it looks.

Not checked: the episodes and videos themselves; whether a still action was meant to be still;
whether any policy trained on these did worse; GR00T datasets whose name and tags don't say so
(8 of the 328 v2.1 datasets above have GR00T's layout); gated ones; and mean/std normalization in
GR00T, which only some configurations use.

## 21. On two public LIBERO checkpoints relia's fixes gained 24 points on one and can't be told apart on the other; for a third its advice was wrong
Finding 19 counted traps in configs. On 25 December 2026 we ran some of those checkpoints: four drawn at
random within each kind of trap (seed 0), before any score was seen, at the commits in
`docs/hub-checkpoint-audit.json`. Two ran. The other two stopped in lerobot, which corrected finding 19.

`lerobot-eval` 0.7.1 on `libero_spatial`, 10 tasks with the same 10 starting states each for both commands
(100 pairs), seed 1000, MuJoCo 3.3.7 on Apple Silicon, judged with `relia import` and `relia compare`:

| Checkpoint | Plain command | With relia's advice | Paired difference |
|---|---|---|---|
| `vlasil/smolvla_20251227_032720_libero_spatial`: 50 steps at 360 px, against 10 steps at 256 px | 42/100 | 66/100 | **+24 (+11 to +36)** |
| `reece-omahoney/smolvla-libero-bsz-256`: 360 px against 256 px, 8 steps in both | 86/100 | 91/100 | +5 (-3 to +13), can't tell yet |

- **vlasil:** 35 starting states succeeded only with the advice, 11 only without. Both flags changed at once,
  so this doesn't say which one did it. By task, none of the ten is settled at 10 pairs each.
- **reece-omahoney:** 9 only at 256 px, 4 only at 360 px. If the 5 points are real, about 306 more
  episodes per setting would settle it. It fits finding 7, where image size alone moved SmolVLA little.
- **X-VLA: relia's advice was wrong.** relia told every X-VLA on LIBERO to use absolute control, measured on
  `lerobot/xvla-libero` (finding 8). `bensturgis/xvla-libero-07` predicts LIBERO's own 7 action numbers, not
  that checkpoint's 20, and its saved action range is that of the relative actions in LIBERO's datasets. We
  wrote down before running it that relative control should win. It did: **69/100 against 2/100**, paired
  +67 (+56 to +75). `relia check-eval` now tells such a checkpoint to stay relative.
- **That X-VLA is not a result of the plain command,** which stops: lerobot 0.7.1's X-VLA step for LIBERO
  sends 9 state numbers, where this one declares 8, and wants at least 10 action numbers. We ran a copy in
  float32 with that step switched off, and with the vision model's sizes, missing from its config, taken
  from `lerobot/xvla-libero`. Two more of the 118 (`bensturgis/xvla-libero-05` and `-09`) declare the same 7
  and 8 and got the same wrong advice; they were not run.
- **The fourth can't run at all:** `JunnDooChoi/slurm_smolvla_ufos_state8_f256_libero_260625` has a field and a
  state layer lerobot doesn't have.
- `vlasil` was loaded without first downloading its base model (`--policy.load_vlm_weights=false`), the same in
  both runs; its own file holds every weight.

Not checked: other suites, including `libero_10`, which the plain command runs by default; 256 px and 10 steps
apart on vlasil; the other 15 checkpoints that run with a trap, so this is no average over them; whether
their authors evaluated them with other flags.

## Not shown
Simulation only; one task per robot (two LIBERO suites; SmolVLA on both, X-VLA on one); stress axes one at a time, except one pair (light and camera shift, finding 14); one demo-quality test (finding 15); leads under about 15 points need 140-200 pairs to settle, and occlusion's hadn't at 200 (finding 16); one or two training seeds per policy, so a gap between two checkpoints is for those weights, not their recipe (finding 17); failure stages say where an
episode stopped, not why; ALOHA labels were checked by one person, so101-sim labels only by a
model spot-check.

# ADR-004: Evaluating VLA policies on the Mac, and their language instruction

*Date: 2026-11-14 · Status: accepted*

## Context
ADR-001 deferred vision-language-action (VLA) policies to a Linux GPU because LIBERO is
Linux-only. The Hub has community SmolVLA fine-tunes for the ALOHA and PushT simulators that
already run here, so the VLA comparison can start without a cloud budget.

## Finding
lerobot 0.7's sim envs report their gym id (e.g. `AlohaTransferCube-v0`) as the language
instruction, while SmolVLA checkpoints are trained on the dataset's sentence ("Pick up the cube
with the right arm and transfer it to the left arm."). A plain run therefore conditions the VLA on
a meaningless prompt. Confirmed by recording the inputs to the policy's preprocessor during a real
rollout.

## Decision
1. `relia run --instruction "<sentence>"` sets the instruction on every sub-env through a wrapper
   (`perturb.Instruction`), under any stress wrapper; stress parameters are still recorded (tested).
2. Use the training dataset's instruction (`meta/tasks.parquet` on the Hub). relia does not
   guess it.
3. Screen community checkpoints with 10 episodes before a full run: relia's stage labels separate
   "integration broken" (never touches anything) from "policy weak" (reaches a later stage).

## First results (10-episode screens)
| Checkpoint | Training | Result |
|---|---|---|
| `crislmfroes/smolvla-aloha-sim-transfer-cube-scripted` | 3k steps × batch 8, scripted demos | 0/10, never touched the cube (arms move: checked) |
| `AleksanderWojsz/smolvla_aloha_sim` | 10k steps × 16, human demos | 0/10, but lifts the cube in 4/10, then drops it |
| `crislmfroes/smolvla-pusht` | 5k steps × 32 | 0/10, barely moves the block in 7/10 |

## Full paired run (50 episodes, seeds 1000–1049, same as ACT)
SmolVLA (`AleksanderWojsz/smolvla_aloha_sim`) succeeds 6% (2–16%, n=50); ACT succeeds 80%
(74–85%, n=200). Verdict: ACT is better by 75 points (+63 to +81). Where they fail on the same 50
seeds:

| Furthest stage held | ACT | SmolVLA |
|---|---|---|
| success | 38 | 3 |
| lifted, never reached the handover | 1 | 0 |
| dropped after lifting | 4 | 6 |
| touched, never lifted | 7 | 23 |
| never touched | 0 | 18 |

(Updated 2026-11-15 after the stage-hold rule: a one-frame contact blip no longer counts as a
lift. Before it, the table read 6 / 5 / 0 for ACT and 14 / 15 / 18 for SmolVLA.)

Both policies fail most at the grasp, but this VLA fine-tune fails much earlier: over a third of its
episodes never reach the cube at all, which ACT never does. A 450M-parameter generalist fine-tuned for 10k steps does not beat a task-specific
policy here. That is a statement about this checkpoint and recipe, not about VLAs in general.

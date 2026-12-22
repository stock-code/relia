# relia vs the alternatives

*2026-11-14, gaps updated 2026-12-22 · Measured on an M1 Pro, lerobot 0.7.0. Raw outputs: `outputs/le_*` (not in git).*

## Head to head with `lerobot-eval`, same policies, same seeds

`lerobot-eval` is what a LeRobot user runs today. Both tools ran 50 episodes from seed 1000.

| | `lerobot-eval` | relia |
|---|---|---|
| **ACT success** | 76% (62.6–85.7), 38/50 | 76% (63–86), 38/50 |
| Episode-level agreement | | **50 of 50 identical** (same rollout loop) |
| **SmolVLA success** | 0% (0–7.1), 0/50, reward 0 in every episode | 6% (2–16), 3/50 |
| Why | Sent `"AlohaTransferCube-v0"` as the language instruction | `--instruction` with the training sentence (ADR-004) |
| SmolVLA episodes that touched the cube | 0 | 32 of 50 |
| How each failure ended | Not reported (max reward per episode only) | Labelled by stage with relia's any-part contact check: 17 never touched, 24 touched without lifting, 6 dropped after lifting |
| Is ACT better than SmolVLA? | Two separate numbers | "ACT is better by 75 points (+63 to +81)" |
| Is ACT better than a community ACT checkpoint? | Two separate numbers, after a full run each | `relia race`: "better" after 20 paired episodes, then stops |
| Is ACT better than its replanning variant? | Two separate numbers | "Can't tell yet: 80% vs 74%; about 270 more episodes each would settle it" (paired interval and episode count, D14-D15) |
| What breaks it | Not covered | 7 stress axes, curves, breaking points (motor noise from 0.018 rad) |
| CI use | Exit 0 regardless | `relia gate`: exit 1 only on a clear, multiple-comparison-corrected regression |
| Human check of labels | None | `relia review` + rule accuracy in the report |
| Output | Logs, JSON, per-episode videos | One shareable HTML report with intervals, verdicts and example clips |
| Speed (ACT, s/episode) | 4.4 | 2.5 with clips and labels (skips the two cameras gym_aloha renders and discards) |

### Second task: Diffusion Policy on PushT (20 episodes, seed 1000)

| | `lerobot-eval` | relia |
|---|---|---|
| Success | 85% (64–95), 17/20 | 65%, 13/20 |
| Same outcome per episode | | 16 of 20: **10/10 in the first batch**, 6/10 in the second |
| Disagreements | | 4, all "lerobot-eval succeeded, relia did not"; exact McNemar p = 0.125 |

Diffusion samples noise at every step, so a seed fixes the scene, not the outcome. Both tools
seed 1000 before the first batch and agree on all 10 episodes. After that, `lerobot-eval` seeds
once and lets the noise stream run on, while relia reseeds each batch from its first seed. That
makes any relia batch reproducible on its own (it is how 30 PushT clips were re-rendered with
identical rows), but it also means the two tools draw different policy noise from the second
batch on. The gap is within noise at n=20. Consequence for comparisons: for stochastic policies,
pairing by seed pairs the scenes, not the policy's own randomness, so paired tests gain less.

**What this shows.**
1. relia's numbers can be trusted as far as lerobot's own: it reproduces `lerobot-eval` episode
   for episode for a deterministic policy (ACT), and for a stochastic one (Diffusion) wherever the
   two share a random seed, because it calls the same `rollout()`.
2. A user evaluating a VLA in lerobot's sims with `lerobot-eval` gets a policy that looks
   completely dead (0/50, reward 0). The cause is the instruction, not the policy. Reported as
   [huggingface/lerobot#5373](https://github.com/huggingface/lerobot/issues/5373).
3. Everything after "what is the rate" is relia's: verdicts, stress, failure stages, gating.

## The wider field

| Tool | What it is | Overlap with relia | Where relia differs |
|---|---|---|---|
| `lerobot-eval` | LeRobot's evaluation script | Success rate + Wilson interval | See above |
| [LIBERO-Plus](https://arxiv.org/abs/2510.13626) (CVPR 2026) | Robustness benchmark: 10,030 LIBERO tasks over 7 perturbation factors (layout, camera, initial state, language, light, texture, sensor noise); in lerobot as `libero_plus`, Linux only | Perturbation axes, VLA fragility findings | A fixed benchmark of tasks, not a tool for your policy and task; no verdicts, episode counts or failure stages. relia could run on top of it |
| [RoboArena](https://arxiv.org/abs/2506.18123) (CoRL 2025) | Crowd-sourced, double-blind pairwise real-world comparisons on DROID, ranked with an extended Bradley-Terry model | Head-to-head comparisons of policies | Real-world and community-scale, for ranking generalist policies; relia is local, sim-first, for one team's checkpoints |
| SimplerEnv | Sim environments matched to real setups for evaluating real-robot policies | Sim evaluation | Environments, not analysis |
| Foxglove, Rerun | Robot log viewing and replay | Looking at failures | Viewing, not measurement or verdicts |
| Internal harnesses (large labs) | Custom eval stacks | Everything | Not available to the other 99% of teams |
| [Inspect Robots](https://github.com/robocurve/inspect-robots) (Robocurve, 2026, MIT) | "Inspect AI for robotics": define a benchmark once, run any VLA on any real rig or simulator via plugins (SO-101 through `lerobot`, WidowX, others), auditable logs, Rerun viewer | Seeded scenes, graders, run logs | Breadth of rigs and logging; its docs show no intervals, paired verdicts, sequential stopping, stress axes or checked failure labels. Complementary: relia's statistics could sit on its logs |
| [FRAME](https://icml.cc/virtual/2026/68331) (ICML 2026) | 15+ metrics on TorchMetrics (task, trajectory quality, safety, efficiency); PushT in sim, SmolVLA and π₀ on an SO-101 | Finds success rates diverge from trajectory quality; trace-level diagnostics | Metrics, not verdicts; its safety metrics need contact sensing on hardware, which relia already reads from the simulator |
| [vla-eval](https://pypi.org/project/vla-eval/) (AI2, 2026) | One harness for LIBERO, CALVIN, SimplerEnv in Docker; reports 2,000 LIBERO episodes in 18 min on one H100 | Running many episodes fast | Throughput and benchmark coverage; results are JSON rates, no failure stages or comparisons. A fast backend relia could drive |

**Position.** Benchmarks supply tasks, viewers supply visibility, `lerobot-eval` supplies a rate.
relia turns any of them into a decision: better or not, what breaks it, how it fails, and whether
to block the merge.

## Gaps this exposed (honest list)
- Real-robot mode has shipped since: `relia race-real` races two checkpoints on an SO-101 and
  `relia guard` checks calibration, camera view and a remote policy server before a session
  ([real-robot.md](real-robot.md)). Not measured yet: a full session's placement accuracy, reset
  time and drift. RoboArena is still ahead for community-scale real-world ranking.
- LIBERO: relia now judges real `lerobot-eval` LIBERO output through `relia import` (findings 7
  and 8 in [findings.md](findings.md)). It still does not drive LIBERO itself, and has not run
  on LIBERO-Plus.
- Failure labels exist for three sim tasks only; a new task needs rules.
- No outside user has run relia yet.
- Failure labels are checked on one task only (ACT transfer-cube: 16 of 17 confirmed by a person,
  94%, 73–99%).

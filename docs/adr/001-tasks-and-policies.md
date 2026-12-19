# ADR-001: Start with PushT (Diffusion) and ALOHA transfer-cube (ACT); LIBERO needs Linux

*Date: 2026-11-14 · Status: accepted*

## Context
The feasibility stage asked: can this Mac (Apple M1 Pro, 32 GB, MPS) run LeRobot policies in
simulation fast enough (≥100 episodes/day) and repeatably, and which tasks and policies should the
harness start with? Setup: Python 3.12 (3.14 fails to build `dm-tree`), `lerobot==0.7.0` with
`evaluation,pusht,aloha,diffusion` extras.

## What we measured (10 episodes each, seed 1000, batch 10)

| Task | Policy | Success (95% CI) | Published | s/episode | Episodes/day | Same seed → same result |
|---|---|---|---|---|---|---|
| PushT | `lerobot/diffusion_pusht` | 80% (49–94) | 65.4% | 71 | ~1,200 | not tested yet |
| ALOHA transfer cube | `lerobot/act_aloha_sim_transfer_cube_human` | 70% (40–89) | 83% | 6 | ~14,000 | yes, all 10 episodes identical |
| LIBERO | SmolVLA / pi0 finetunes | not run | — | — | — | — |

Both measured rates sit inside their intervals around the published numbers. Ten episodes can't
tell 65% from 80%, which is the point of this project.

## Findings that change the plan
1. **Old Hub checkpoints don't load in lerobot 0.7.0.** They need conversion to the processor
   format (`python -m lerobot.processor.migrate_policy_normalization`). `diffusion_pusht` also
   fails conversion because its config stores shapes as lists; `scripts/migrate_checkpoint.py`
   wraps the converter and fixes that. Converted models live in `outputs/models/` (not in git).
2. **ALOHA's simulator crashes in worker processes on macOS.** Run it with
   `--eval.use_async_envs=false`.
3. **LIBERO is Linux-only in lerobot's packaging** (`hf-libero` is restricted to Linux). VLA
   policies on LIBERO need a Linux GPU machine.
4. **`lerobot-eval` already reports a 95% confidence interval** (`pc_success_ci95`). "Add error
   bars" is not a gap on its own. relia's value must be what comes after: trials needed to separate
   two policies, paired comparisons on shared seeds, perturbation sensitivity, and failure taxonomy.

## Decision
- Build the harness on **ALOHA transfer-cube + ACT** first (fast, repeatable), then **PushT +
  Diffusion** (slower, different policy family).
- Add ALOHA insertion + ACT (`lerobot/act_aloha_sim_insertion_human`) as a third pair when the
  runner exists.
- Defer VLA policies on LIBERO to a Linux GPU run once the harness works; decide budget then.

## Consequences
- The feasibility gate passes (≥2 pairs, ≥100 episodes/day).
- Design doc §1 and §7 updated: the gap is diagnosis and comparison, not bare intervals.
- Open: repeatability of PushT (Diffusion samples noise; the seed must cover it), and whether
  wrapping lerobot's APIs needs per-version pins.

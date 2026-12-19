# ADR-005: Comparing two policies on a real robot

*Date: 2026-11-19 · Status: accepted*

## Context
On a real arm every episode costs a person's time: the scene is reset by hand and success is
marked by eye. That is where an early stop saves the most. In simulation relia pairs episodes on
replayed starting states and counts only pairs on states not seen before, because outcomes on a
replayed state are correlated. A real table with a few taped marks would repeat after one lap,
so the test would stop counting after 5 to 10 pairs.

## Decision
1. **A fresh random placement for every pair.** relia draws the object's position and rotation
   from the workspace (snapped to 1 cm and 15° so a person can place it in seconds), seeded so
   the schedule can be reproduced. Both policies run from that placement. Pairs are then
   independent draws, which the anytime-valid test needs, and pairing still removes the
   easy-vs-hard placement variance. Stored as `params["placement"]`, not `params["start"]`
   (which means a replayed simulator state).
2. **Random, balanced order within pairs.** In each block of two pairs one runs A first and one
   runs B first, so drift over a session (servo heat, light, reset habits) can't favor one side.
3. **Check after every pair.** The episode is the expensive part, not the check; the e-value
   test stays valid however often it is checked.
4. **Never half a pair.** Both rows are written after the second episode. A session stopped in
   between moves the lone row to `orphans.jsonl` on resume and runs the pair again. A "redo"
   mark (robot fault, misplaced object) reruns only that episode and is counted in the rows.
5. **The robot and the person are interfaces.** `relia.real` imports no torch or lerobot; tests
   and the demo use a fake robot with fixed success rates.

## Measured on the fake robot (1,000 simulated sessions each, α = 0.05, up to 300 pairs)
| A vs B success | decided | median pairs | 90th percentile |
|---|---|---|---|
| 80% vs 40% | 100% | 25 | 51 |
| 90% vs 70% | 99.9% | 61 | 135 |
| 80% vs 60% | 99.2% | 76 | 186 |
| 60% vs 60% (no difference) | 3.8% wrongly | | |
| 90% vs 90% (no difference) | 2.0% wrongly | | |

## Not checked
Real placement accuracy (target ±5 mm), how long a reset takes, and whether outcomes drift
within a session on a real arm. Reopen if placing takes longer than the episode itself.

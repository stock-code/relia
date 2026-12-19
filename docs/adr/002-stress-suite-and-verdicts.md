# ADR-002: Verdicts, stress curves and reward-stage failure labels

*Date: 2026-11-14 · Status: accepted*

## Decision
1. **The product is verdicts, not numbers.** `lerobot-eval` already prints an interval (ADR-001),
   so relia's output is three answers: is B better than A (with the episodes still needed when it
   can't tell), what breaks it (a stress curve and breaking point per axis), and how it fails.
2. **Stress axes are wrappers at the observation/action boundary**, so they work for any env:
   brightness, sensor noise, occlusion, camera shift, action noise, control latency. One physics
   axis, object placement, patches ALOHA's own pose sampler. Severity 0 is an exact no-op (tested
   for every axis); random draws are seeded by the episode seed, so paired policies see identical
   stress.
3. **Verdict rule:** "better" only when the 95% Newcombe interval of the difference excludes 0;
   "no meaningful difference" only when the whole interval sits within ±5 points; otherwise "can't
   tell yet" with the episodes per policy that would settle the observed gap. Paired runs also
   report the exact McNemar p-value.
4. **Breaking point:** the lowest severity whose whole interval sits below the baseline interval.
   Conservative on purpose: a dip inside the noise is not a break.
5. **Failure labels come from the simulator's reward stages** (contact checks for ALOHA, goal
   coverage for PushT): the furthest stage reached, or a drop after it. Exact for these tasks
   (update 2026-11-15: a stage must hold 2 frames to count, after human review found one-frame
   contact blips labelled as lifts);
   tasks without rules say so instead of guessing. A human review page is deferred: it adds little
   while labels are exact. (Later reviews: the simulator only measures finger contact, so relia
   now records contact by any robot part and cube movement itself.)
6. **Demo comparison:** ACT transfer-cube vs the same weights replanning every 50 steps instead of
   100. A community ACT checkpoint was tried first and failed 4 of 4 by never touching the cube,
   most likely missing normalization after conversion; relia's labels flagged that immediately.

## Consequences
- Stress cells run fewer episodes than baselines (40 vs 200), so their intervals are wider; the
  breaking-point rule accounts for that.
- The report is one self-contained HTML file with small clips embedded, so it can be shared as is.
- **Ranking axes (revised after the first full run).** Axes are ordered by earliest breaking point,
  then by mean success across severities. Ordering by the single lowest rate tied two axes at 0%
  and named the milder one (sensor noise, 38% at severity 0.5) over the harsher one (motor noise,
  0% at 0.5). The summary also lists every axis that holds up, with the episodes per cell, so "no
  clear drop" is read as a sample-size statement, not a guarantee.
- **The policy's failure mode comes from baseline episodes only.** Counting stressed episodes too
  let the stress design (which axes, how many cells) decide the "most common failure".

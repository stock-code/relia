# ADR-008: Partial credit (scores in [0, 1]) next to success

*Date: 2026-12-22 · Status: accepted*

## Context
relia compared policies on success alone. Many evaluations record more: an inspect-robots
progress scorer, a vla-evaluation-harness success metric that is a fraction, stage progress on a
multi-step task. Collapsing these to pass/fail throws away the difference between a policy that
got 80% of the way and one that never started. Snyder et al. ("Beyond Binary Success", RSS 2026,
arXiv 2603.13616) report up to 50% fewer trials than binary sequential tests when comparing on
bounded partial credit with safe, anytime-valid inference.

## Decision
1. **A row may carry `score` in [0, 1].** Absent means only success was recorded; `store.score`
   then reads success as 1 or 0. Rows are refused when a score is outside [0, 1] or not a number.
   The key is written only when set, so older relia versions still read new rows.
2. **Importers keep it when the source has it:** a CSV `score` column, an inspect-robots scorer
   value in [0, 1] (before `--threshold` turns it into success), a vla-evaluation-harness numeric
   `metrics.success`.
3. **`compare --metric score`** compares mean scores. The fixed-size interval is Student's t on
   the paired differences (Welch's when unpaired), cluster-robust when starting states repeat: an
   approximation, good from about 30 pairs, stated as such.
4. **`compare --metric score --sequential`** is a betting e-process on paired differences
   d in [-1, 1]: wealth prod(1 + lambda_i d_i), the stake set from earlier pairs only (GRAPA,
   Waudby-Smith and Ramdas), capped at 0.5. Under "no difference" it is a nonnegative martingale,
   so by Ville's inequality it passes 1/alpha with probability at most alpha, however often it is
   checked. This one is exact.
5. **Success stays the default** everywhere. `gate`, `race` and `race-real` don't take scores yet.

## Consequences
- Measured on simulated paired scores (`tests/test_scores.py` and the PR's runs): with no
  difference, checked after every pair, 38 of 2000 runs called a winner (1.9%, within alpha 5%).
  Where only progress differed, success alone decided 37 of 500 races in 300 pairs and scores
  decided all 500 (median 40 pairs). At 50% vs 65% success with progress, the median stop fell
  from 210 to 60 pairs.
- A score is only as good as its scorer: a progress metric that rewards the wrong thing makes a
  confident wrong answer. Reports keep success alongside.
- Rows that fall back to 1/0 are counted and said, so a mixed comparison is never silent.

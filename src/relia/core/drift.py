"""After deployment: has a policy's success rate dropped below what it showed before?

Feed it the deployed episodes in the order they happened. It raises an alarm the first time the
evidence that the rate is below the baseline passes 1/alpha, and it can be checked after every
episode, forever, without raising false alarms more than alpha of the time (an anytime-valid
test, like the paired one in stats.py).

The statistic is a mixture of likelihood ratios against the baseline rate p0, over rates q
below p0. Each ratio has expectation 1 when the true rate is p0 and less than 1 when it is
higher, so the mixture is a test supermartingale for "rate >= p0", and Ville's inequality
bounds the chance it ever reaches 1/alpha by alpha.

On partial credit in [0, 1] (monitor_scores) the same holds with bets in place of likelihood
ratios: each bettor's wealth prod(1 + lam * (m0 - x)) has expectation at most 1 when the mean is
at least m0, so their average is a test supermartingale for "mean >= m0"."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from relia.core.stats import NO_SPREAD_MIN, _mean_ci, no_spread, wilson


@dataclass
class Drift:
    alarm_at: int | None  # episodes seen when the alarm fired, or None
    e_value: float  # evidence at the alarm, or after the last episode
    baseline: float
    n: int
    successes: int
    sentence: str
    mean: float | None = None  # mean score, with --metric score


def _ratios(p0: float, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-success and per-failure log ratios for q evenly spread in (0, p0)."""
    q = p0 * np.arange(1, grid + 1) / (grid + 1)
    return np.log(q / p0), np.log((1 - q) / (1 - p0))


def monitor(outcomes: list[bool], baseline: float, alpha: float = 0.05, grid: int = 99) -> Drift:
    if not 0 < baseline < 1:
        raise ValueError("the baseline rate must be strictly between 0 and 1")
    win, lose = _ratios(baseline, grid)
    k = 0
    log_e = 0.0
    threshold = math.log(1 / alpha)
    for n, ok in enumerate(outcomes, 1):
        k += ok
        terms = k * win + (n - k) * lose
        top = float(terms.max())
        log_e = top + math.log(float(np.exp(terms - top).mean()))
        if log_e >= threshold:
            lo, hi = wilson(k, n)
            return Drift(n, math.exp(log_e), baseline, n, k, (
                f"Dropped: after {n} episodes the success rate is {k}/{n} = {k / n:.0%} "
                f"(95% interval {lo:.0%} to {hi:.0%}), below the baseline {baseline:.0%} "
                f"(evidence {math.exp(log_e):.0f} vs the {1 / alpha:.0f} needed; checked after "
                "every episode, valid under peeking)."
            ))  # fmt: skip
    n = len(outcomes)
    rate = f"{k}/{n} = {k / n:.0%}" if n else "no episodes yet"
    return Drift(None, math.exp(log_e), baseline, n, k, (
        f"No drop detected: {rate}, baseline {baseline:.0%} (evidence {math.exp(log_e):.1f} vs "
        f"the {1 / alpha:.0f} needed). Keep feeding episodes; the test stays valid."
    ))  # fmt: skip


def baseline_from(k: int, n: int) -> float:
    """The baseline to monitor against when it comes from an earlier run: the lower end of that
    run's 95% interval, so an alarm means the rate fell below anything that run supports."""
    return wilson(k, n)[0]


def monitor_scores(
    scores: list[float], baseline: float, alpha: float = 0.05, grid: int = 99,
    successes: list[bool] | None = None,
) -> Drift:  # fmt: skip
    """`monitor` on partial credit: alarm the first time the evidence that the mean score is
    below `baseline` passes 1/alpha, checked after every episode. The evidence is the mean
    wealth of bettors staking lam_j = j / (grid + 1) / (1 - baseline) against the baseline,
    so no bet can lose everything on a score of 1. `successes`, each episode's success flag,
    only fills the Drift's success count (a score of 1 is not a success, nor the reverse);
    without it that count is the episodes that scored 1."""
    if successes is not None and len(successes) != len(scores):
        raise ValueError("one success flag per score")
    flags = successes if successes is not None else [x == 1.0 for x in scores]
    if not 0 < baseline < 1:
        raise ValueError("the baseline mean score must be strictly between 0 and 1")
    if any(not 0.0 <= x <= 1.0 for x in scores):
        raise ValueError("scores must be from 0 to 1")
    lam = np.arange(1, grid + 1) / (grid + 1) / (1 - baseline)
    log_w = np.zeros(grid)
    threshold = math.log(1 / alpha)
    log_e, total, succ = 0.0, 0.0, 0
    for n, x in enumerate(scores, 1):
        total += x
        succ += bool(flags[n - 1])
        log_w += np.log1p(lam * (baseline - x))
        top = float(log_w.max())
        log_e = top + math.log(float(np.exp(log_w - top).mean()))
        if log_e >= threshold:
            m = total / n
            return Drift(n, math.exp(log_e), baseline, n, succ, (
                f"Dropped: after {n} episodes the mean score is {m:.2f}{_interval(scores[:n])}, "
                f"below the baseline {baseline:.2f} (evidence {math.exp(log_e):.0f} vs the "
                f"{1 / alpha:.0f} needed; checked after every episode, valid under peeking)."
            ), m)  # fmt: skip
    n = len(scores)
    m = total / n if n else None
    now = f"mean score {m:.2f}{_interval(scores)} over {n} episodes" if n else "no episodes yet"
    return Drift(None, math.exp(log_e), baseline, n, succ, (
        f"No drop detected: {now}, baseline {baseline:.2f} (evidence {math.exp(log_e):.1f} vs "
        f"the {1 / alpha:.0f} needed). Keep feeding episodes; the test stays valid."
    ), m)  # fmt: skip


def score_ci(scores: list[float]) -> tuple[float, float] | None:
    """The 95% t interval of the mean score, clipped to [0, 1]; None below 2 episodes."""
    if len(scores) < 2:
        return None
    m, half, _ = _mean_ci(scores)
    return max(0.0, m - half), min(1.0, m + half)


def _interval(scores: list[float]) -> str:
    ci = score_ci(scores)
    return f" (95% interval {ci[0]:.2f} to {ci[1]:.2f})" if ci else ""


def baseline_from_scores(scores: list[float]) -> float:
    """`baseline_from` on partial credit: the lower end of the earlier run's 95% interval of
    its mean score. Every score the same below NO_SPREAD_MIN episodes gives an interval with no
    width, which few episodes don't prove: refused, as compare and gate refuse such a gap."""
    ci = score_ci(scores)
    if ci is None:
        raise ValueError("needs at least 2 episodes for an interval of its mean score")
    if no_spread(*ci) and len(scores) < NO_SPREAD_MIN:
        raise ValueError(
            f"its {len(scores)} scores have no spread, so its interval has no width; at least "
            f"{NO_SPREAD_MIN} episodes are needed before that counts"
        )
    return ci[0]

"""Statistics for success rates: intervals, comparisons, and how many trials a question needs.

Success rates near the top (90%+) are where reliability lives, and where the textbook normal
interval fails (it can exceed 100% and under-covers). Everything here is exact or score-based.
Standard library only, so the core runs without numpy or torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

Z95 = 1.959963984540054  # two-sided 95%


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float]:
    """Interval for p2 - p1 (Newcombe's hybrid score method, from two Wilson intervals)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


def newcombe_paired(
    both: int, only_a: int, only_b: int, neither: int, z: float = Z95
) -> tuple[float, float]:
    """Interval for B's rate minus A's on paired episodes (Newcombe 1998, method 10).

    Two Wilson intervals combined with the correlation between paired outcomes, so episodes on
    shared seeds give a narrower interval than treating the runs as independent."""
    n = both + only_a + only_b + neither
    ka, kb = both + only_a, both + only_b
    pa, pb = ka / n, kb / n
    la, ua = wilson(ka, n, z)
    lb, ub = wilson(kb, n, z)
    num = both * neither - only_a * only_b
    if num > 0:
        num = max(num - n / 2, 0.0)
    den = math.sqrt(ka * (n - ka) * kb * (n - kb))
    phi = num / den if den else 0.0
    t = pa - pb  # A - B, as in the paper
    below = math.sqrt((pa - la) ** 2 - 2 * phi * (pa - la) * (ub - pb) + (ub - pb) ** 2)
    above = math.sqrt((ua - pa) ** 2 - 2 * phi * (ua - pa) * (pb - lb) + (pb - lb) ** 2)
    return (max(-1.0, -(t + above)), min(1.0, -(t - below)))


def clustered_paired(
    a: list[bool], b: list[bool], clusters: list, z: float = Z95
) -> tuple[float, float, float]:
    """Interval for B's rate minus A's on paired episodes that repeat starting states.

    Episodes on one starting state are not independent (on LIBERO the seed picks none, so repeat
    chunks replay the same ones), so the variance is computed over starting states, not episodes
    (cluster-robust, with the small-sample factor m/(m-1)). Returns (lo, hi, design effect): how
    many times larger the variance is than if every episode were independent."""
    sums: dict = {}
    for x, y, c in zip(a, b, clusters, strict=True):
        s = sums.setdefault(c, [0, 0])
        s[0] += int(y) - int(x)
        s[1] += 1
    n, m = len(a), len(sums)
    d = sum(s for s, _ in sums.values()) / n
    if m < 2:
        return (-1.0, 1.0, math.inf)
    var = m / (m - 1) * sum((s - d * k) ** 2 for s, k in sums.values()) / n**2
    per_ep = [int(y) - int(x) for x, y in zip(a, b, strict=True)]
    naive = sum((v - d) ** 2 for v in per_ep) / (n - 1) / n
    half = z * math.sqrt(var)
    deff = var / naive if naive else 1.0
    return (max(-1.0, d - half), min(1.0, d + half), deff)


ONE_START = (
    "they share one starting state, so more episodes on it won't settle it; "
    "run more starting states"
)


def scale_need(need: int | None, deff: float) -> int | None:
    """Episodes needed when repeats of a starting state carry less information than new ones:
    scaled by the design effect; None when there's only one state (no number of episodes on it
    settles anything)."""
    if need is None or math.isinf(deff):
        return None
    return math.ceil(need * deff) if deff > 1 else need


def repeats(clusters: list | None) -> bool:
    """True when some starting state holds more than one episode."""
    return clusters is not None and len(set(clusters)) < len(clusters)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for paired outcomes: b = only A succeeded, c = only B."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


norm_ppf = NormalDist().inv_cdf  # inverse standard normal CDF


def trials_needed(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int | None:
    """Episodes per policy to detect p1 vs p2 with a two-sided test (unpaired, conservative for
    paired seeds). None when the rates are equal: no finite sample separates them."""
    if abs(p1 - p2) < 1e-9:
        return None
    za, zb = norm_ppf(1 - alpha / 2), norm_ppf(power)
    pbar = (p1 + p2) / 2
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(num * num / (p1 - p2) ** 2)


def trials_needed_paired(
    p_only_a: float, p_only_b: float, alpha: float = 0.05, power: float = 0.8
) -> int | None:
    """Paired episodes to detect the gap with a two-sided paired test (Connor 1987), from the
    share of seeds only A solves and only B solves. None when they are equal."""
    delta = p_only_b - p_only_a
    if abs(delta) < 1e-9:
        return None
    psi = p_only_a + p_only_b
    za, zb = norm_ppf(1 - alpha / 2), norm_ppf(power)
    num = za * math.sqrt(psi) + zb * math.sqrt(max(psi - delta * delta, 0.0))
    return math.ceil(num * num / (delta * delta))


def trials_for_margin(p: float, margin: float, z: float = Z95) -> int:
    """Episodes needed so a 95% interval around rate p has half-width <= margin."""
    p = min(max(p, 0.01), 0.99)
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


@dataclass(frozen=True)
class Verdict:
    """Answer to "is B better than A?" in plain words, with the numbers behind it."""

    decision: str  # "B better" | "A better" | "can't tell yet" | "no meaningful difference"
    diff: float  # pB - pA
    diff_ci: tuple[float, float]
    p_value: float | None  # exact McNemar when paired
    more_trials: int | None  # extra episodes per policy to settle it (when undecided)
    sentence: str


def signed_points(x: float) -> str:
    """A difference in signed points. An end within half a point of zero keeps one significant
    digit, so "-0.3" (the interval holds zero) and "+0.3" (it doesn't) never both print "+0"."""
    p = x * 100
    return f"{p:+.1g}" if 0 < abs(p) < 0.5 else f"{round(p) + 0:+d}"


def compare(
    a: list[bool], b: list[bool], paired: bool, names: tuple[str, str] = ("A", "B"),
    margin: float = 0.05, clusters: list | None = None,
) -> Verdict:  # fmt: skip
    """Compare two policies' outcomes. With `paired`, a[i] and b[i] share seed and perturbation.

    `clusters` names each pair's starting state; when some repeat, the interval and the
    episodes still needed account for it (see `clustered_paired`).

    "Better" only when the 95% interval of the difference excludes zero; "no meaningful
    difference" only when the whole interval sits within +-margin. Anything else is "can't tell
    yet", with the episodes still needed if the observed gap were real."""
    na, nb = len(a), len(b)
    ka, kb = sum(a), sum(b)
    lo, hi = newcombe_diff(ka, na, kb, nb)
    d = kb / nb - ka / na
    p = None
    if paired:
        if na != nb:
            raise ValueError("paired comparison needs equal episode counts")
        both = sum(1 for x, y in zip(a, b, strict=True) if x and y)
        only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
        only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
        p = mcnemar_exact(only_a, only_b)
        lo, hi = newcombe_paired(both, only_a, only_b, na - both - only_a - only_b)
    deff = 1.0
    if paired and repeats(clusters):
        lo, hi, deff = clustered_paired(a, b, clusters)  # type: ignore[arg-type]
    an, bn = names
    pct = f"{abs(d) * 100:.0f} points"
    ci = f"95% interval {signed_points(lo)} to {signed_points(hi)} points"
    if lo > 0:
        return Verdict(
            "B better", d, (lo, hi), p, None, f"{bn} is better than {an} by {pct} ({ci})."
        )
    if hi < 0:
        lead = f"95% interval {signed_points(-hi)} to {signed_points(-lo)} points"
        return Verdict(
            "A better", d, (lo, hi), p, None, f"{an} is better than {bn} by {pct} ({lead})."
        )
    if -margin <= lo and hi <= margin:
        return Verdict(
            "no meaningful difference", d, (lo, hi), p, None,
            f"No difference larger than {margin * 100:.0f} points ({ci}).",
        )  # fmt: skip
    need = (
        trials_needed_paired(only_a / na, only_b / na)
        if paired
        else trials_needed(ka / na, kb / nb)
    )
    need = scale_need(need, deff)  # repeats of a starting state carry less information
    more = None if need is None else max(0, need - min(na, nb))
    rates = f"{an} {ka / na * 100:.0f}% vs {bn} {kb / nb * 100:.0f}%"
    lead = f"{bn if d > 0 else an} leads by {pct}" if d else "no gap"
    tail = (
        ONE_START
        if math.isinf(deff)
        else f"if that gap is real, about {more} more episodes per policy would settle it"
        if more
        else "the observed gap is too small to settle with a practical number of episodes"
    )
    if d < 0:  # A leads: state the interval as A's lead, as "A better" does
        ci = f"95% interval {signed_points(-hi)} to {signed_points(-lo)} points"
    sentence = f"Can't tell yet: {rates}; {lead} ({ci}); {tail}."
    return Verdict("can't tell yet", d, (lo, hi), p, more, sentence)


@dataclass
class Sequential:
    decision: str  # "B better" | "A better" | "can't tell yet"
    stopped_at: int | None  # paired episodes used when it decided
    e_value: float  # evidence against "no difference" at the stop (or at the end)
    sentence: str


def e_value_paired(only_a: int, only_b: int) -> float:
    """Evidence against "no difference" from the discordant pairs, valid at any stopping time.

    Under no difference, each pair where exactly one policy succeeds is a fair coin. The e-value
    is a uniform mixture over the coin's bias divided by the fair-coin likelihood; by Ville's
    inequality it exceeds 1/alpha, ever, with probability at most alpha. So it can be checked
    after every batch without inflating false "better" calls."""
    n = only_a + only_b
    log_e = math.lgamma(only_a + 1) + math.lgamma(only_b + 1) - math.lgamma(n + 2) + n * math.log(2)
    return math.exp(log_e)


def sequential_paired(
    a: list[bool], b: list[bool], alpha: float = 0.05, check_every: int = 10,
    names: tuple[str, str] = ("A", "B"), unit: str = "seeds",
) -> Sequential:  # fmt: skip
    """Walk paired outcomes in seed order, checking every `check_every` pairs and at the end;
    stop at the first check where the evidence passes 1/alpha (a sequential test, after STEP,
    Snyder et al., RSS 2025, but with a simpler anytime-valid e-value)."""
    if len(a) != len(b):
        raise ValueError("paired comparison needs equal episode counts")
    an, bn = names
    every = "after every pair" if check_every == 1 else f"every {check_every} episodes"
    only_a = only_b = 0
    e = 1.0
    for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
        only_a += x and not y
        only_b += y and not x
        if i % check_every and i != len(a):
            continue
        e = e_value_paired(only_a, only_b)
        if e >= 1 / alpha and only_a != only_b:
            win, lose = (bn, an) if only_b > only_a else (an, bn)
            sentence = (
                f"{win} is better than {lose} after {i} paired episodes: {win} alone succeeded "
                f"on {max(only_a, only_b)} {unit}, {lose} alone on {min(only_a, only_b)} "
                f"(evidence {e:.0f} vs the {1 / alpha:.0f} needed; checked {every}, "
                "valid under peeking)."
            )
            return Sequential("B better" if win == bn else "A better", i, e, sentence)
    sentence = (
        f"Can't tell yet after {len(a)} paired episodes: {an} alone succeeded on {only_a} {unit}, "
        f"{bn} alone on {only_b} (evidence {e:.1f} vs the {1 / alpha:.0f} needed). Keep "
        "running; the test stays valid however often it is checked."
    )
    return Sequential("can't tell yet", None, e, sentence)


# ---- partial credit: scores in [0, 1] ------------------------------------------------------


# Student t's 97.5% quantile for 1 to 30 degrees of freedom (the standard table)
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
         2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
         2.060, 2.056, 2.052, 2.048, 2.045, 2.042)  # fmt: skip


def _t975(df: float) -> float:
    """Student t's 97.5% quantile: the table up to 30 degrees of freedom (rounded down, so the
    interval errs wide), then Cornish-Fisher in 1/df (within 0.1% from there)."""
    if not math.isfinite(df):
        return Z95
    if df < 1:
        return math.inf
    if df <= 30:
        return _T975[int(df) - 1]
    z = Z95
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + g1 / df + g2 / df**2 + g3 / df**3


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (Lentz's method)."""
    tiny, c, d = 1e-300, 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return h


def _t_cdf(t: float, df: float) -> float:
    """Student t's CDF, through the regularized incomplete beta function."""
    x = df / (df + t * t)
    a, b = df / 2, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - lbeta)
    tail = (
        front * _betacf(a, b, x) / a
        if x < (a + 1) / (a + b + 2)
        else 1 - (front * _betacf(b, a, 1 - x) / b if x < 1 else 0.0)
    )  # P(|T| > |t|)
    return 1 - tail / 2 if t >= 0 else tail / 2


def t_ppf(p: float, df: float) -> float:
    """Student t's p quantile (p > 0.5), by bisection on the CDF; the normal one past 1e6 df."""
    if not math.isfinite(df) or df > 1e6:
        return norm_ppf(p)
    if df <= 0:
        return math.inf
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < p:
        lo, hi = hi, hi * 2
        if hi > 1e12:
            return math.inf
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def score_diff(
    a: list[float], b: list[float], paired: bool, clusters: list | None = None, p: float = 0.975
) -> tuple[float, float, float, int | None]:
    """The mean difference b - a of two policies' scores in [0, 1] and its two-sided interval at
    quantile p (0.975: 95%): Student's t on the paired differences (cluster-robust when starting
    states repeat), Welch's when unpaired; with the episodes per policy that would see the gap.
    Needs 2 or more episodes per policy."""
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    if paired:
        if na != nb:
            raise ValueError("paired comparison needs equal episode counts")
        d, half, sd = _mean_ci([y - x for x, y in zip(a, b, strict=True)], clusters, p)
        need = _score_need(d, sd)
    else:
        d = mb - ma
        va = sum((x - ma) ** 2 for x in a) / max(na - 1, 1)
        vb = sum((x - mb) ** 2 for x in b) / max(nb - 1, 1)
        se2 = va / na + vb / nb
        den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        df = se2**2 / den if den else math.inf  # no spread at all: the gap is exact
        half = _tq(p, df) * math.sqrt(se2)
        need = _score_need(d, math.sqrt(va + vb))
    return d, max(-1.0, d - half), min(1.0, d + half), need


def _tq(p: float, df: float) -> float:
    return _t975(df) if p == 0.975 else t_ppf(p, df)


def _mean_ci(
    d: list[float], clusters: list | None = None, p: float = 0.975
) -> tuple[float, float, float]:
    """(mean, half-width of its t interval at quantile p (95% by default), the per-episode sd
    behind it). With repeated clusters the standard error comes from the cluster sums (episodes
    from one starting state are not independent)."""
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    se, df = sd / math.sqrt(n), n - 1
    if clusters is not None and repeats(clusters):
        sums: dict = {}
        for x, c in zip(d, clusters, strict=True):
            sums[c] = sums.get(c, 0.0) + (x - m)
        g = len(sums)
        se = math.sqrt(g / (g - 1) * sum(v * v for v in sums.values())) / n if g > 1 else math.inf
        df = g - 1
    return m, _tq(p, df) * se, sd


def _score_need(gap: float, sd: float, power_z: float = 0.8416) -> int | None:
    """Episodes per policy for a t test to see a gap this size with 80% power."""
    if gap == 0 or sd == 0:
        return None
    return math.ceil(((Z95 + power_z) * sd / abs(gap)) ** 2)


# episodes per policy before a score gap with no spread at all (a zero-width interval) counts:
# 2 episodes that each moved by 0.3 are not proof of a 0.3 gap
NO_SPREAD_MIN = 30


NO_SPREAD_WIDTH = 0.005  # half a point of score: an interval this narrow prints as "+30 to +30"


def no_spread(lo: float, hi: float) -> bool:
    """An interval with no width worth the name: narrower than half a point of score, so it
    prints as one number. Below NO_SPREAD_MIN episodes that only happens when nearly every gap is
    the same (float rounding included: 0.5 - 0.2 and 0.7 - 0.4 differ in the last bit), which
    is not proof of the gap."""
    return hi - lo < NO_SPREAD_WIDTH


def compare_scores(
    a: list[float], b: list[float], paired: bool, names: tuple[str, str] = ("A", "B"),
    margin: float = 0.05, clusters: list | None = None,
) -> Verdict:  # fmt: skip
    """Compare two policies' mean scores in [0, 1] (partial credit). The same four answers as
    `compare`: "better" when the 95% interval of the mean difference excludes zero, "no
    meaningful difference" when it sits within +-margin. The interval is Student's t on the
    paired differences (Welch's when unpaired), cluster-robust when starting states repeat: an
    approximation that is good from about 30 episodes; use the sequential test for an exact
    anytime-valid answer."""
    na, nb = len(a), len(b)
    if not na or not nb:
        raise ValueError("compare needs scores for both policies")
    ma, mb = sum(a) / na, sum(b) / nb
    if (min(na, nb) if not paired else na) < 2:  # one episode has no spread to measure
        d = mb - ma
        sentence = (
            f"Can't tell yet: mean score {names[0]} {ma:.2f} vs {names[1]} {mb:.2f} from "
            f"{min(na, nb)} episode{'s' if min(na, nb) != 1 else ''}; at least 2 per policy are "
            "needed for an interval."
        )
        return Verdict("can't tell yet", d, (-1.0, 1.0), None, None, sentence)
    d, lo, hi, need = score_diff(a, b, paired, clusters)
    an, bn = names
    n = na if paired else min(na, nb)
    if no_spread(lo, hi) and n < NO_SPREAD_MIN:  # every gap the same: few don't prove it
        sentence = (
            f"Can't tell yet: mean score {an} {ma:.2f} vs {bn} {mb:.2f}; the scores have no "
            f"spread, so {n} episodes can't settle it (at least {NO_SPREAD_MIN} per policy are "
            "needed)."
        )
        return Verdict("can't tell yet", d, (lo, hi), None, None, sentence)
    pts = f"{abs(d) * 100:.0f} points of mean score"
    ci = f"95% interval {signed_points(lo)} to {signed_points(hi)} points"
    if lo > 0:
        return Verdict("B better", d, (lo, hi), None, None,
                       f"{bn} is better than {an} by {pts} ({ci}).")  # fmt: skip
    if hi < 0:
        lead = f"95% interval {signed_points(-hi)} to {signed_points(-lo)} points"
        return Verdict("A better", d, (lo, hi), None, None,
                       f"{an} is better than {bn} by {pts} ({lead}).")  # fmt: skip
    if -margin <= lo and hi <= margin:
        return Verdict("no meaningful difference", d, (lo, hi), None, None,
                       f"No difference in mean score larger than {margin * 100:.0f} points "
                       f"({ci}).")  # fmt: skip
    more = None if need is None else max(0, need - min(na, nb))
    if d < 0:
        ci = f"95% interval {signed_points(-hi)} to {signed_points(-lo)} points"
    lead = f"{bn if d > 0 else an} leads by {pts}" if d else "no gap"
    tail = (
        f"if that gap is real, about {more} more episodes per policy would settle it"
        if more
        else "the observed gap is too small to settle with a practical number of episodes"
    )
    sentence = f"Can't tell yet: mean score {an} {ma:.2f} vs {bn} {mb:.2f}; {lead} ({ci}); {tail}."
    return Verdict("can't tell yet", d, (lo, hi), None, more, sentence)


BET_CAP = 0.5  # the largest stake per pair; with |d| <= 1 the wealth never reaches 0


def e_process_scores(d: list[float]) -> list[float]:
    """Wealth of a bettor against "mean difference 0" on paired differences d in [-1, 1], after
    each pair: prod(1 + lambda_i * d_i), the stake lambda_i set from the pairs before i only
    (GRAPA, after Waudby-Smith and Ramdas, 2024), capped at 0.5 either way. Under no difference
    it is a nonnegative martingale, so by Ville's inequality it ever reaches 1/alpha with
    probability at most alpha: it can be checked after every pair."""
    out, log_w, s, ss = [], 0.0, 0.0, 0.0
    for i, x in enumerate(d):
        mu = s / (i + 1)  # shrunk toward 0 by one prior pair
        var = (0.25 + ss) / (i + 1)
        lam = max(-BET_CAP, min(BET_CAP, mu / (var + mu * mu)))
        log_w += math.log1p(lam * x)
        out.append(math.exp(log_w))
        s += x
        ss += (x - mu) ** 2
    return out


def sequential_paired_scores(
    a: list[float], b: list[float], alpha: float = 0.05, check_every: int = 10,
    names: tuple[str, str] = ("A", "B"), unit: str = "seeds",
) -> Sequential:  # fmt: skip
    """`sequential_paired` on partial credit: paired scores in [0, 1], in seed order, checked
    every `check_every` pairs and at the end; stop when the betting e-process passes 1/alpha.
    Uses every pair's difference in progress, not only the pairs where one policy alone
    succeeded, so it decides sooner when progress differs (N-SCORE, Snyder et al., RSS 2026)."""
    if len(a) != len(b):
        raise ValueError("paired comparison needs equal episode counts")
    d = [y - x for x, y in zip(a, b, strict=True)]
    wealth = e_process_scores(d)
    an, bn = names
    every = "after every pair" if check_every == 1 else f"every {check_every} episodes"
    e = 1.0
    for i in range(1, len(d) + 1):
        if i % check_every and i != len(d):
            continue
        e = wealth[i - 1]
        gap = sum(d[:i]) / i
        if e >= 1 / alpha and gap != 0:
            win, lose = (bn, an) if gap > 0 else (an, bn)
            mw = sum(b[:i]) / i if win == bn else sum(a[:i]) / i
            ml = sum(a[:i]) / i if win == bn else sum(b[:i]) / i
            sentence = (
                f"{win} is better than {lose} after {i} paired episodes: mean score {mw:.2f} vs "
                f"{ml:.2f} on the same {unit} (evidence {e:.0f} vs the {1 / alpha:.0f} needed; "
                f"checked {every}, valid under peeking)."
            )
            return Sequential("B better" if win == bn else "A better", i, e, sentence)
    n = len(d)
    sentence = (
        f"Can't tell yet after {n} paired episodes: mean score {an} {sum(a) / n:.2f}, {bn} "
        f"{sum(b) / n:.2f} (evidence {e:.1f} vs the {1 / alpha:.0f} needed). Keep running; the "
        "test stays valid however often it is checked."
    )
    return Sequential("can't tell yet", None, e, sentence)

"""Rank three or more policies from per-trial rows, and say which places in the order are real.

A leaderboard prints one order. With 20 trials a task, neighbours are often closer than their
noise, so the order is partly luck. `rank` resamples the trials (a bootstrap, seeded, so a rerun
gives the same numbers) and reports, per policy, its mean score with a 95% interval, the range of
ranks it lands in across 95% of resamples, and whether it is clearly ahead of the next one.

Trials are resampled within their task (group). When every policy in a task ran the same slots
(same seeds or starting states), slots are resampled together, which keeps the pairing; otherwise
each policy's trials are resampled on their own. Trials are assumed independent within a task:
rig or day effects would make the real intervals wider. Each neighbour pair is judged at 95% on
its own, with no correction for how many pairs there are.
Standard library only.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path

RESAMPLES = 2000


@dataclass(frozen=True)
class Trial:
    policy: str
    group: str  # task: trials are resampled within it
    slot: Hashable | None  # what pairs trials across policies (seed, start); None: unpaired
    score: float  # 0 to 1 (success is 1)


@dataclass(frozen=True)
class Place:
    policy: str
    n: int
    mean: float
    ci: tuple[float, float]
    rank_range: tuple[int, int]
    separated: bool | None  # clearly ahead of the next policy; None for the last
    gap_ci: tuple[float, float] | None  # its lead over the next policy, 95% interval


@dataclass(frozen=True)
class Ranking:
    rows: list[Place]
    paired: bool  # every task resampled by shared slots
    same_groups: bool  # every policy ran the same tasks; if not, means aren't comparable


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))]


def rank(trials: Iterable[Trial], resamples: int = RESAMPLES, seed: int = 0) -> Ranking:
    by: dict[str, dict[str, list[Trial]]] = defaultdict(lambda: defaultdict(list))
    for t in trials:
        by[t.group][t.policy].append(t)
    policies = sorted({p for g in by.values() for p in g})
    n = {p: sum(len(by[g].get(p, ())) for g in by) for p in policies}
    mean = {p: sum(t.score for g in by.values() for t in g.get(p, ())) / n[p] for p in policies}
    groups_of = {p: frozenset(g for g in by if p in by[g]) for p in policies}

    def slots(ts: list[Trial]):
        s = [t.slot for t in ts]
        return None if None in s or len(set(s)) != len(s) else set(s)

    plan = {}  # group -> shared slot list (paired) or None
    for g, per in by.items():
        sets = [slots(ts) for ts in per.values()]
        same = len(per) > 1 and all(s is not None and s == sets[0] for s in sets)
        plan[g] = sorted(sets[0], key=repr) if same else None

    rng = random.Random(seed)
    boot = {p: [] for p in policies}
    for _ in range(resamples):
        total = dict.fromkeys(policies, 0.0)
        for g, per in by.items():
            if plan[g] is not None:
                drawn = rng.choices(plan[g], k=len(plan[g]))
                for p, ts in per.items():
                    score = {t.slot: t.score for t in ts}
                    total[p] += sum(score[s] for s in drawn)
            else:
                for p, ts in per.items():
                    total[p] += sum(t.score for t in rng.choices(ts, k=len(ts)))
        for p in policies:
            boot[p].append(total[p] / n[p])

    order = sorted(policies, key=lambda p: (-mean[p], p))
    ranks = {p: [] for p in policies}
    for i in range(resamples):
        tie = {p: rng.random() for p in policies}
        for r, p in enumerate(sorted(policies, key=lambda p: (-boot[p][i], tie[p])), 1):
            ranks[p].append(r)

    rows = []
    for i, p in enumerate(order):
        gap = sep = None
        if i + 1 < len(order):
            q = order[i + 1]
            d = [x - y for x, y in zip(boot[p], boot[q], strict=True)]
            gap = (_pct(d, 0.025), _pct(d, 0.975))
            sep = gap[0] > 0
        rows.append(
            Place(
                p,
                n[p],
                mean[p],
                (_pct(boot[p], 0.025), _pct(boot[p], 0.975)),
                (int(_pct(ranks[p], 0.025)), int(_pct(ranks[p], 0.975))),
                sep,
                gap,
            )
        )
    paired = bool(plan) and all(v is not None for v in plan.values())
    return Ranking(rows, paired, len(set(groups_of.values())) == 1)


def from_episodes(episodes: Iterable, metric: str = "success") -> list[Trial]:
    """relia rows (baseline cell only): one policy per run, paired on each episode's slot.
    metric "score": each row's partial credit in [0, 1] (success as 1/0 where it has none)."""
    from relia.core.store import score

    def value(e) -> float:
        return score(e) if metric == "score" else float(e.success)

    return [Trial(e.run, e.task, e.slot, value(e)) for e in episodes if e.cell == ("baseline", 0.0)]


def _score(text: str) -> float | None:
    t = text.strip().lower()
    if t in ("", "none", "null", "nan"):
        return None
    if t in ("true", "yes"):
        return 1.0
    if t in ("false", "no"):
        return 0.0
    x = float(t)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"score {text!r} is outside 0 to 1")
    return x


def from_csv(
    path: Path,
    policy_cols: list[str],
    score_col: str,
    group_col: str | None = None,
    slot_col: str | None = None,
) -> tuple[list[Trial], int]:
    """Trials from any table, one row per trial. Several policy columns are joined (model and
    settings). Returns the trials and how many rows had no score (skipped)."""
    out, skipped = [], 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = _score(row[score_col])
            if s is None:
                skipped += 1
                continue
            policy = " ".join(row[c] for c in policy_cols)
            group = row[group_col] if group_col else "all"
            out.append(Trial(policy, group, row[slot_col] if slot_col else None, s))
    return out, skipped

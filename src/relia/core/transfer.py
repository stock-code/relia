"""How far simulation is from the real robot, and whether its ranking holds there.

For each checkpoint: its rate in sim, its rate on the real robot, and the gap (real minus sim)
with a 95% interval. For each pair of checkpoints: does the real robot pick the winner sim picked?

Sim and real episodes are never pooled, and never paired with each other: sim seed 1000 and real
trial 1000 are different episodes, so the gap treats them as independent samples. Two checkpoints
in the same place are compared as `relia compare` does it (paired on shared seeds or placements).
Only baseline episodes count. Every interval comes from `relia.core.stats`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations

from relia.core import store
from relia.core.axes import ENVS
from relia.core.completeness import completeness
from relia.core.demo import notices
from relia.core.report import _mean_ci, mean_score, pair, starts
from relia.core.stats import (
    NO_SPREAD_MIN,
    NO_SPREAD_WIDTH,
    _score_need,
    compare,
    compare_scores,
    signed_points,
    trials_needed,
    wilson,
)

BASELINE = ("baseline", 0.0)
STATUSES = ("confirmed", "flipped", "underpowered_real", "real_tie", "sim_tie")
SIDES = ("sim", "real")
Rows = list[store.Episode]


def needed_on_real(
    margin: float, a: Sequence[float], b: Sequence[float], metric: str = "success"
) -> int | None:
    """Real episodes per checkpoint to see a gap as large as sim's (80% power, unpaired).

    Taken at the rates the real robot shows, not sim's: 8 points between 90% and 98% take far
    fewer episodes than 8 points around 50%. The real rate is pulled toward 50% by two successes
    and two failures, so 0 of 3 isn't read as exactly 0. On scores it uses the real spread; None
    when there is none to use."""
    margin = abs(margin)
    if metric == "score":
        if _flat(a) or _flat(b):
            return None
        return _score_need(margin, math.hypot(_mean_ci(list(a))[2], _mean_ci(list(b))[2]))
    centre = (sum(a) + sum(b) + 2) / (len(a) + len(b) + 4)
    lo = min(max(centre - margin / 2, 0.0), 1.0 - margin)
    return trials_needed(lo, lo + margin)


def _flat(xs: Sequence[float]) -> bool:
    """Too few scores to know their spread: one, or under 30 that are all the same. Three runs
    that each score 0.5 do not prove a mean of exactly 0.5."""
    return len(xs) < 2 or (len(xs) < NO_SPREAD_MIN and max(xs) - min(xs) < NO_SPREAD_WIDTH)


def _judge(a: list, b: list, metric: str, paired: bool, clusters: list | None = None):
    """(difference b - a, its 95% interval, the decision), as `relia compare` decides it. The
    interval is the whole range, -1 to 1, when a side's scores can't show their spread."""
    if metric != "score":
        v = compare(a, b, paired=paired, clusters=clusters)
        return v.diff, list(v.diff_ci), v.decision
    v = compare_scores(a, b, paired=paired, clusters=clusters)
    gaps = [[y - x for x, y in zip(a, b, strict=True)]] if paired else [a, b]
    if any(_flat(xs) for xs in gaps):
        return v.diff, [-1.0, 1.0], "can't tell yet"
    return v.diff, list(v.diff_ci), v.decision


def _replayed(eps: Rows) -> tuple[int, int]:
    """(episodes that record a starting state, how many different ones there are)."""
    seen = [(e.task, e.params["start"]) for e in eps if e.params.get("start") is not None]
    return len(seen), len(set(seen))


def _side(eps: Rows, metric: str) -> dict:
    out = {"run": eps[0].run, "tasks": sorted({e.task for e in eps}), "n": len(eps)}
    if metric == "score":
        s = mean_score(eps)
        flat = _flat([store.score(e) for e in eps])
        return {**out, "mean": s.mean, "ci": None if flat or not s.ci else list(s.ci)}
    k = sum(e.success for e in eps)
    return {**out, "k": k, "rate": k / len(eps), "ci": list(wilson(k, len(eps)))}


def _versus(a: Rows, b: Rows, metric: str) -> dict:
    """Checkpoint B minus A in one place, judged as `relia compare` judges it."""
    value = store.score if metric == "score" else lambda e: e.success
    if any(len({e.slot for e in eps}) < len(eps) for eps in (a, b)):
        # a seed used twice (two sessions in one file): count every episode, don't pair
        xa, xb, paired = [value(e) for e in a], [value(e) for e in b], False
    else:
        xa, xb, paired = pair(a, b, value=value)
    diff, ci, verdict = _judge(xa, xb, metric, paired, starts(a, b) if paired else None)
    return {"diff": diff, "diff_ci": ci, "verdict": verdict, "paired": paired,
            "n_a": len(xa), "n_b": len(xb)}  # fmt: skip


def _winner(side: dict) -> str | None:
    return {"A better": "a", "B better": "b"}.get(side["verdict"])


def _status(sim: dict, real: dict) -> str:
    s, r = _winner(sim), _winner(real)
    if s is None:
        return "sim_tie"
    if r is None:
        # a real interval inside ±5 points is an answer, not a lack of episodes
        return "real_tie" if real["verdict"] == "no meaningful difference" else "underpowered_real"
    return "confirmed" if s == r else "flipped"


def _lead(side: dict, who: str) -> str:
    """The gap as WHO's lead, in points, with its 95% interval."""
    d, (lo, hi) = side["diff"], side["diff_ci"]
    if who == "a":
        d, lo, hi = -d, -hi, -lo
    if (lo, hi) == (-1.0, 1.0):
        return f"{signed_points(d)} points, no interval"
    return f"{signed_points(d)} points, 95% {signed_points(lo)} to {signed_points(hi)}"


def _episodes(side: dict) -> str:
    a, b = side["n_a"], side["n_b"]
    return f"{a} episodes each" if a == b else f"{a} and {b} episodes"


def _sentence(
    a: str, b: str, sim: dict, real: dict, status: str, need: int | None, replayed: bool
) -> str:
    s = _winner(sim)
    if s is None:
        text = f"sim does not separate {a} and {b} ({b} {_lead(sim, 'b')})"
        r = _winner(real)
        who = {"a": a, "b": b}.get(r)
        return text + (
            f"; the real robot picks {who} ({_lead(real, r)})."
            if r
            else f"; neither does the real robot ({b} {_lead(real, 'b')})."
        )
    win, lose = (a, b) if s == "a" else (b, a)
    in_sim = f"sim picks {win} over {lose} ({_lead(sim, s)})"
    if status == "confirmed":
        return f"{in_sim} and so does the real robot ({_lead(real, s)})."
    if status == "flipped":
        other = "b" if s == "a" else "a"
        return f"RANK REVERSAL: {in_sim}, but the real robot picks {lose} ({_lead(real, other)})."
    if status == "real_tie":
        return (
            f"{in_sim}; the real robot shows no gap larger than 5 points ({win} {_lead(real, s)})."
        )
    text = f"{in_sim}; the real robot can't tell yet ({win} {_lead(real, s)}, {_episodes(real)}). "
    n = min(real["n_a"], real["n_b"])
    if replayed:
        return text + "Its episodes replay the same starting states: it takes new ones to settle."
    if need is None:
        return text + (
            "Too few real scores to know their spread: run at least "
            f"{NO_SPREAD_MIN} per checkpoint."
        )
    if need <= n and abs(real["diff"]) >= abs(sim["diff"]) and real["diff"] * sim["diff"] > 0:
        return text + "Its lead is as large as sim's, on too few episodes to be sure: run more."
    if need <= n:
        return text + (
            f"About {need} each would show a gap as large as sim's, so the gap is probably "
            "smaller on the real robot."
        )
    return text + f"A gap as large as sim's takes about {need} real episodes per checkpoint."


def _names(xs) -> str:
    xs = list(xs)
    return ", ".join(xs[:3]) + (f" and {len(xs) - 3} more" if len(xs) > 3 else "")


def _notes(points: list[tuple[str, dict[str, Rows]]], raw, metric: str) -> list[str]:
    """What the numbers can't say on their own: rows left out, and what was not checked."""
    out = []
    for (name, sides), (_, *full) in zip(points, raw, strict=True):
        for side, everything in zip(SIDES, full, strict=True):
            eps = sides[side]
            if left := len(everything) - len(eps):
                out.append(f"{name}: {left} stress episodes in {side} are not counted "
                           "(baseline only).")  # fmt: skip
            missing = sum(e.score is None for e in eps)
            if metric == "score" and missing:
                out.append(
                    f"{missing} of {name}'s {len(eps)} {side} episodes record no score: they "
                    "count as 1 for a success and 0 for a failure."
                )
            count, states = _replayed(eps)
            if states < count:
                out.append(
                    f"{name}: {count} {side} episodes replay {states} starting states, "
                    f"so the {side} interval and the gap's are narrower than they should be."
                )
        # lerobot-eval and IsaacLab-Arena only ever run simulators
        known = {*ENVS, "lerobot-eval", "isaaclab-arena"}
        if envs := sorted({e.env for e in sides["real"]} & known):
            out.append(
                f"{name}: its real episodes were run in the {_names(envs)} simulator, so this is "
                "not a sim-to-real gap."
            )
    differ: dict[tuple[str, str], list[str]] = {}
    for name, sides in points:
        ts, tr = (sorted({e.task for e in sides[s]}) for s in SIDES)
        if ts != tr:
            differ.setdefault((_names(ts), _names(tr)), []).append(name)
    for (ts, tr), who in differ.items():
        out.append(
            f"{', '.join(who)}: sim ran {ts}, the real robot {tr}; not checked that they are the "
            "same task."
        )
    for side in SIDES:
        if len({frozenset(e.task for e in sides[side]) for _, sides in points}) > 1:
            out.append(f"The checkpoints ran different {side} tasks: their {side} rates are not "
                       "comparable.")  # fmt: skip
    return out


def transfer(checkpoints: list[tuple[str, Rows, Rows]], metric: str = "success") -> dict:
    """The transfer report for (name, sim rows, real rows) checkpoints: what `relia transfer
    --json` prints. Needs baseline rows on both sides of each."""
    points = []
    for name, sim, real in checkpoints:
        sides = {
            side: [e for e in eps if e.cell == BASELINE]
            for side, eps in (("sim", sim), ("real", real))
        }
        for side, eps in sides.items():
            if not eps:
                raise ValueError(f"{name} has no baseline episodes in {side}")
            if metric == "score" and all(e.score is None for e in eps):
                raise ValueError(
                    f"--metric score needs rows that record a score; {name}'s {len(eps)} {side} "
                    "episodes record none: use --metric success"
                )
        points.append((name, sides))

    value = store.score if metric == "score" else lambda e: e.success
    rows = []
    for name, sides in points:
        xs = [[value(e) for e in sides[s]] for s in SIDES]
        gap, ci, decision = _judge(*xs, metric, paired=False)
        verdict = {"A better": "real lower", "B better": "real higher"}.get(decision, decision)
        rows.append({"name": name, **{s: _side(sides[s], metric) for s in SIDES},
                     "gap": gap, "gap_ci": ci, "gap_verdict": verdict})  # fmt: skip

    pairs = []
    for (a, ea), (b, eb) in combinations(points, 2):
        sim, real = (_versus(ea[s], eb[s], metric) for s in SIDES)
        status = _status(sim, real)
        need = None
        replayed = any(n > states for n, states in (_replayed(e["real"]) for e in (ea, eb)))
        if status == "underpowered_real" and not replayed:
            xs = [[value(e) for e in eps["real"]] for eps in (ea, eb)]
            need = needed_on_real(sim["diff"], *xs, metric)
        pairs.append({"a": a, "b": b, "status": status, "sim": sim, "real": real,
                      "real_trials_needed": need,
                      "sentence": _sentence(a, b, sim, real, status, need, replayed)})  # fmt: skip
    notes = _notes(points, checkpoints, metric)
    if any(p["real_trials_needed"] for p in pairs):
        notes.append(
            "Episodes needed: 80% power, unpaired, at the rates the real robot shows so far."
        )
    return {
        "metric": metric,
        "checkpoints": rows,
        "pairs": pairs,
        "counts": {s: sum(p["status"] == s for p in pairs) for s in STATUSES},
        "notes": notes,
        "notices": notices([eps for _, sides in points for eps in sides.values()]),
        "completeness": [
            {"checkpoint": name, "side": s, **completeness(sides[s])}
            for name, sides in points
            for s in SIDES
        ],
    }


def side_text(side: dict) -> str:
    """One checkpoint in one place: the count (or mean and n) with its 95% interval."""
    ci = side["ci"]
    if "k" in side:
        p = 100 * side["rate"]
        return f"{side['k']}/{side['n']}, {p:.0f}% ({100 * ci[0]:.0f} to {100 * ci[1]:.0f}%)"
    if ci is None:
        return f"{side['mean']:.2f} (n={side['n']}, no interval)"
    return f"{side['mean']:.2f} ({ci[0]:.2f} to {ci[1]:.2f}, n={side['n']})"


def gap_text(c: dict) -> str:
    """real - sim in points, with its 95% interval."""
    lo, hi = c["gap_ci"]
    if (lo, hi) == (-1.0, 1.0):
        return f"{signed_points(c['gap'])} (no interval: too few scores to know their spread)"
    return f"{signed_points(c['gap'])} ({signed_points(lo)} to {signed_points(hi)})"


def headline(d: dict) -> str:
    """The answer in one line: how many pairs hold, or one checkpoint's gap."""
    if not d["pairs"]:
        c = d["checkpoints"][0]
        return {
            "real lower": f"{c['name']} does worse on the real robot than in sim",
            "real higher": f"{c['name']} does better on the real robot than in sim",
            "no meaningful difference": f"{c['name']}: no gap larger than 5 points",
        }.get(c["gap_verdict"], f"{c['name']}: can't tell yet if real differs from sim")
    n = d["counts"]
    said = {
        "confirmed": "confirmed",
        "flipped": "rank reversal" + "s" * (n["flipped"] > 1),
        "underpowered_real": "too close to call on the real robot",
        "real_tie": "tied on the real robot",
        "sim_tie": "not separated by sim",
    }
    if len(d["pairs"]) == 1:
        p = d["pairs"][0]
        return f"{p['a']} vs {p['b']}, {said[p['status']]}"
    return f"{len(d['pairs'])} pairs: " + ", ".join(f"{n[s]} {t}" for s, t in said.items() if n[s])


def lines(d: dict) -> list[str]:
    """The report for a terminal."""
    on = "mean score (0 to 1)" if d["metric"] == "score" else "success"
    table = [("checkpoint", "sim", "real", "real - sim, points", "")]
    table += [(c["name"], side_text(c["sim"]), side_text(c["real"]), gap_text(c), c["gap_verdict"])
              for c in d["checkpoints"]]  # fmt: skip
    width = [max(len(r[i]) for r in table) for i in range(5)]
    out = [*d["notices"], f"Sim-to-real transfer on {on}, baseline episodes, 95% intervals:"]
    out += [
        "  " + "  ".join(f"{x:<{w}}" for x, w in zip(r, width, strict=True)).rstrip() for r in table
    ]
    if d["pairs"]:
        out.append("Does sim's order hold on the real robot? (each pair at 95% on its own)")
        wide = max(len(p["status"]) for p in d["pairs"])
        out += [f"  {p['status']:<{wide}}  {p['sentence']}" for p in d["pairs"]]
    return out + [f"note: {n}" for n in d["notes"]]

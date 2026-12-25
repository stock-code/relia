"""Did every episode that was started leave a result? A rate over the ones that did is too high when
the ones that didn't were mostly failures: a worker that crashed, a trial with no score, or a
harness that stops at the first N episodes to finish and drops the slow ones still running
(Isaac-GR00T #814).

relia never changes the recorded k/n for it. It says what is missing, and what the rate would be if
all of that had failed. Three things are looked for, and a complete run says nothing:
- episodes the reader saw no result for (`note_missing`, set by relia.core.importer);
- tasks with far fewer episodes than the count most tasks share;
- parallel envs that finished unevenly many episodes while successes ended sooner than failures.
  That alone proves nothing (a harness can let every started episode finish), so it is worded as
  a question about the harness, and never counted as missing."""

from __future__ import annotations

from collections import Counter, defaultdict

from relia.core import store
from relia.core.stats import wilson

KEY = "missing_episodes"  # in one row's params: {why: how many}, summed over a run's rows
UNKNOWN = "unknown"  # the run says it did not finish, and not how much of it is missing
BASELINE = ("baseline", 0.0)
FAR_FEWER = 0.8  # a task under this share of the common count is behind
SOONER = 0.8  # successes at most this share as long as failures: stopping early would drop failures


def note_missing(rows: list[store.Episode], why: dict[str, int]) -> None:
    """Record on ROWS (one task's, or a whole run's) that episodes have no result, by reason. It is
    kept on one row, so runs imported in parts add up; `{UNKNOWN: 1}` when the count isn't known."""
    why = {k: n for k, n in why.items() if n > 0}
    if rows and why:
        have = rows[0].params.get(KEY) or {}
        rows[0].params[KEY] = {k: have.get(k, 0) + why.get(k, 0) for k in {**have, **why}}


def _s(n: int, what: str = "episode") -> str:
    return f"{n} {what}{'s' * (n != 1)}"


def _short_tasks(eps: list[store.Episode]) -> list[dict]:
    """Tasks far behind the count most tasks have: [] without a count that half of them share."""
    counts = Counter(e.task for e in eps)
    if len(counts) < 3:
        return []
    common, tasks = Counter(counts.values()).most_common(1)[0]
    if tasks * 2 < len(counts) or tasks < 2:
        return []
    return [{"task": t, "episodes": n, "of": common} for t, n in sorted(counts.items())
            if n < FAR_FEWER * common]  # fmt: skip


def _uneven_envs(eps: list[store.Episode]) -> dict | None:
    """Parallel envs whose episode counts differ by more than a fixed quota would leave, when
    successes also ended sooner than failures; None otherwise, or when neither was recorded."""
    groups = defaultdict(Counter)
    for e in eps:
        if "env_id" in e.params:
            p = e.params
            groups[e.task, p.get("rebuild_index"), p.get("rank_index")][p["env_id"]] += 1
    uneven = [c for c in groups.values() if len(c) > 1 and max(c.values()) - min(c.values()) > 1]
    won = [e.steps for e in eps if e.success and e.steps > 0]
    lost = [e.steps for e in eps if not e.success and e.steps > 0]
    if not (uneven and won and lost):
        return None
    won_len, lost_len = sum(won) / len(won), sum(lost) / len(lost)
    if won_len > SOONER * lost_len:
        return None
    return {
        "envs": sum(len(c) for c in uneven),
        "fewest": min(min(c.values()) for c in uneven),
        "most": max(max(c.values()) for c in uneven),
        "mean_steps_success": won_len,
        "mean_steps_failure": lost_len,
        "running_at_most": sum(len(c) - 1 for c in uneven),  # one just finished when it stopped
    }


def completeness(eps: list[store.Episode]) -> dict:
    """What one run's rows say of episodes with no result: the recorded successes and episodes
    (at baseline when there are any), `missing` by `reasons`, `unknown`, the uneven tasks and envs,
    the `worst_case` rate (everything not there counted as a failure; None when nothing is known
    to be missing) and the `warnings` in words."""
    every = eps
    eps = [e for e in eps if e.cell == BASELINE] or eps
    reasons: Counter = Counter()
    by_task: Counter = Counter()
    for e in every:
        for why, n in (e.params.get(KEY) or {}).items():
            reasons[why] += n
            by_task[e.task] += n if why != UNKNOWN else 0
    unknown = bool(reasons.pop(UNKNOWN, 0))
    k, n, missing = sum(e.success for e in eps), len(eps), sum(reasons.values())
    tasks = _short_tasks(eps)
    behind = sum(max(0, t["of"] - t["episodes"] - by_task[t["task"]]) for t in tasks)
    envs = _uneven_envs(eps)
    running = envs["running_at_most"] if envs else 0
    out = {
        "run": eps[0].run if eps else None, "successes": k, "episodes": n, "missing": missing,
        "reasons": dict(reasons), "unknown": unknown, "short_tasks": tasks, "uneven_envs": envs,
        "worst_case": None, "warnings": [],
    }  # fmt: skip
    if not n:
        return out

    def worst(more: int) -> str:
        lo, hi = wilson(k, n + more)
        return f"{k}/{n + more} ({k / (n + more):.0%}, 95% interval {lo:.0%} to {hi:.0%})"

    if total := missing + behind + running:
        ci = wilson(k, n + total)
        out["worst_case"] = {"k": k, "n": n + total, "rate": k / (n + total), "ci": list(ci)}
    said = out["warnings"]
    if missing:
        why = ", ".join(f"{m} {w}" for w, m in sorted(reasons.items(), key=lambda x: (-x[1], x[0])))
        said.append(
            f"{out['run']}: {_s(missing)} {'has' if missing == 1 else 'have'} no result ({why}), "
            f"so {k}/{n} leaves {'it' if missing == 1 else 'them'} out. If "
            f"{'it' if missing == 1 else 'all of them'} failed: {worst(missing)}."
        )
    if unknown:
        said.append(
            f"{out['run']}: this run did not finish, and its file doesn't say how many episodes "
            f"are missing: {k}/{n} covers only the ones that ended."
        )
    if tasks:
        named = ", ".join(f"{t['task']} {t['episodes']} of {t['of']}" for t in tasks[:3])
        more = f" and {len(tasks) - 3} more" if len(tasks) > 3 else ""
        gone = sum(t["of"] - t["episodes"] for t in tasks)
        said.append(
            f"{out['run']}: {len(tasks)} of {len({e.task for e in eps})} tasks "
            f"{'has' if len(tasks) == 1 else 'have'} far fewer episodes than the rest ({named}"
            f"{more}). If the {gone} not there were dropped and had failed: "
            f"{worst(missing + behind)}."
        )
    if envs:
        said.append(
            f"{out['run']}: its parallel envs finished {envs['fewest']} to {envs['most']} episodes "
            f"each, and successes ended sooner than failures ({envs['mean_steps_success']:.0f} "
            f"against {envs['mean_steps_failure']:.0f} steps on average). That is fine if the "
            "harness let every started episode finish; if the harness stopped at the first ones "
            f"to finish, up to {running} still running were dropped, likely failures "
            f"(Isaac-GR00T #814). If they all failed: {worst(missing + behind + running)}."
        )
    return out

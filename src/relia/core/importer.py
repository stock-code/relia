"""Turn lerobot-eval output into relia rows, so compare, gate and report work on any benchmark.

lerobot-eval writes `eval_info.json`: per task, each episode's success, max reward and summed
reward. It records no reward trace or steps, so:
- seeds: lerobot 0.7.1 records each episode's seed (`per_task[k].metrics.per_episode`, #5424),
  used as recorded. 0.7.0 and earlier record none, so they are rebuilt from the run's `--seed`:
  lerobot-eval gives episode i of every task the seed `seed + i`.
- failures stay unlabelled: relia's rules need the reward trace, which the file doesn't have.
- a suite's tasks share seeds, so each row's task names its task id and pairing is per task
  (relia's own envs, ALOHA and PushT, keep their gym ids).
- LIBERO rows record their starting state (`params["start"]`): the seed doesn't pick it, so a
  second chunk replays the first's, and intervals must count starting states, not episodes.
Standard library only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from relia.core import store
from relia.core.axes import ENVS
from relia.core.check import LANGUAGE_POLICIES


def _read(path: Path) -> tuple[dict, dict]:
    folder = path if path.is_dir() else path.parent
    info = json.loads((folder / "eval_info.json" if path.is_dir() else path).read_text())
    desc_file = folder / "task_descriptions.json"
    descriptions = json.loads(desc_file.read_text()) if desc_file.exists() else {}
    return info, descriptions


def _tasks(info: dict, task: str | None) -> list[tuple[str, int, list[dict]]]:
    """(task group, task id, episodes) per task: success, rewards and maybe a seed per episode."""
    if "per_task" in info:
        out = []
        for t in info["per_task"]:
            t = t if isinstance(t, dict) else {}
            m = t.get("metrics") or {}
            need = ["metrics"] if not m else ["successes", "max_rewards", "sum_rewards"]
            missing = [k for k in need if k not in (t if k == "metrics" else m)]
            if missing:
                raise ValueError(
                    f"per_task entry {t.get('task_group', '?')} {t.get('task_id', '?')} has no "
                    f"{', '.join(missing)}: is this lerobot-eval's eval_info.json from a run "
                    "that finished?"
                )
            n = len(m["successes"])
            if not (len(m["max_rewards"]) == len(m["sum_rewards"]) == n):
                raise ValueError(
                    f"{t['task_group']} {t['task_id']}: per-episode lists differ in length"
                )
            recorded = m.get("per_episode") or []  # lerobot 0.7.1 and later
            if recorded and len(recorded) != n:
                raise ValueError(
                    f"{t['task_group']} {t['task_id']}: per-episode lists differ in length"
                )
            eps = [
                {
                    "success": m["successes"][i],
                    "max_reward": m["max_rewards"][i],
                    "sum_reward": m["sum_rewards"][i],
                    "seed": recorded[i].get("seed") if recorded else None,
                }
                for i in range(n)
            ]
            out.append((t["task_group"], int(t["task_id"]), eps))
        return out
    if "per_episode" in info:  # one task, written by eval_policy directly
        if not task:
            raise ValueError("this eval_info.json has no task names: pass --task")
        return [(task, 0, info["per_episode"])]
    raise ValueError("not a lerobot-eval eval_info.json: no per_task or per_episode")


LIBERO_STARTS = 50  # starting states per LIBERO task


def _params(e: dict, group: str, i: int) -> dict:
    """Rewards, plus the starting state where the episode index picks it: lerobot-eval's LIBERO
    gives episode i starting state i (mod 50) whatever the seed, so chunks replay them."""
    params = {"max_reward": e.get("max_reward"), "sum_reward": e.get("sum_reward")}
    if group.startswith("libero"):
        params["start"] = i % LIBERO_STARTS
    return params


def import_eval(
    path: Path,
    run: str,
    policy: str,
    env: str,
    start_seed: int | None = 1000,
    task: str | None = None,
    policy_type: str | None = None,
) -> list[store.Episode]:
    """Rows for every episode in a lerobot-eval output folder (or its eval_info.json)."""
    info, descriptions = _read(Path(path))
    tasks = _tasks(info, task)
    rows = []
    for group, tid, eps in tasks:
        # relia's own envs name a task by its gym id, so imported rows pair with `relia run` rows.
        # Elsewhere a group is a suite (LIBERO), and the id is kept even for a run of one task.
        name = group if env in ENVS else f"{group}:{tid}"
        instruction = descriptions.get(f"{group}_{tid}")
        if policy_type in LANGUAGE_POLICIES and instruction in (group, name):
            raise ValueError(
                f"{policy_type} was given the gym id {instruction!r} as its instruction, so its "
                "score measures a meaningless prompt (lerobot #5373); rerun with its instruction"
            )
        for i, e in enumerate(eps):
            seed = e.get("seed")
            if seed is None:
                if start_seed is None:
                    raise ValueError(
                        "this file records no seeds: pass the run's --seed (lerobot default: 1000)"
                    )
                seed = start_seed + i
            rows.append(
                store.Episode(
                    run=run,
                    policy=policy,
                    env=env,
                    task=name,
                    seed=int(seed),
                    axis="baseline",
                    severity=0.0,
                    success=bool(e["success"]),
                    steps=0,  # not recorded by lerobot-eval
                    rewards=[],
                    params=_params(e, group, i),
                    setup={"source": "lerobot-eval", "instruction": instruction},
                )
            )
    return rows


def is_inspect_robots_log(path: Path) -> bool:
    """True for an inspect-robots EvalLog (a JSON file with `eval` and `samples`)."""
    path = Path(path)
    if path.is_dir() or path.suffix != ".json":
        return False
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and "samples" in d and "eval" in d


def import_inspect_robots(
    path: Path, run: str, scorer: str | None = None, threshold: float = 1.0
) -> list[store.Episode]:
    """Rows for every trial in an inspect-robots EvalLog (1.0): one per scene and epoch.

    Pairing is by scene and epoch (the row's task and seed), which also holds on a real robot,
    where no seed controls the world; the reset seed is kept in `params`. A trial succeeds when
    the scorer's value is at least `threshold`. Abstained (None) and errored ({}) trials are
    skipped. Failures carry the termination reason the run stated, not an inferred label.
    """
    return inspect_robots_rows(json.loads(Path(path).read_text()), run, scorer, threshold)


def inspect_robots_rows(
    d: dict, run: str, scorer: str | None = None, threshold: float = 1.0
) -> list[store.Episode]:
    """`import_inspect_robots` on a log already loaded: the file's JSON, or `EvalLog.to_dict()`
    (the inspect-robots analyzer passes the log re-scored from its annotations)."""
    ev = d["eval"]
    if not d["samples"]:
        raise ValueError("no trials in this log: did the run finish?")
    if any(not isinstance(s, dict) or "epochs" not in s for s in d["samples"]):
        raise ValueError(
            "this log's samples have no epochs: it looks like a plain Inspect AI log, and relia "
            "reads inspect-robots logs (one score per scene and epoch)"
        )
    names = [r["name"] for r in ev.get("rubrics", [])]
    capability = [r["name"] for r in ev.get("rubrics", []) if r.get("kind") == "capability"]
    first_scores = next((e for s in d["samples"] for e in s["epochs"] if e), {})
    name = scorer or (capability or names or list(first_scores) or [None])[0]
    if name is None or (names and name not in names) or (not names and name not in first_scores):
        raise ValueError(
            f"no scorer {name!r} in this log; it has {', '.join(names or first_scores)}"
        )
    info = ev.get("embodiment_info") or {}
    made_by = {
        "source": "inspect-robots",
        "inspect_robots_version": ev.get("inspect_robots_version"),
        "eval_seed": ev.get("seed"),
        "embodiment": ev.get("embodiment"),
        "simulated": info.get("is_simulated"),
        "environment_id": ev.get("environment_id"),
        "environment_revision": ev.get("environment_revision"),
        "scorer": name,
        "threshold": threshold,
    }
    rows = []
    for s in d["samples"]:
        reasons = s.get("termination_reasons") or []
        events = s.get("events") or []
        for epoch, scores in enumerate(s["epochs"]):
            value = scores.get(name) if scores else None
            if value is None:  # abstained, or the trial errored
                continue
            ok = float(value) >= threshold
            reason = reasons[epoch] if epoch < len(reasons) else None
            reset = next(
                (x["data"].get("seed") for x in (events[epoch] if epoch < len(events) else [])
                 if x.get("kind") == "reset"),
                None,
            )  # fmt: skip
            rows.append(
                store.Episode(
                    run=run,
                    policy=ev.get("policy_checkpoint") or ev.get("policy") or "unknown",
                    env=ev.get("embodiment") or "inspect-robots",
                    task=f"{ev['task']}/{s['scene_id']}",
                    seed=epoch,
                    axis="baseline",
                    severity=0.0,
                    success=ok,
                    steps=0,
                    rewards=[],
                    label=None if ok else f"ended: {reason or 'unknown'}",
                    params={
                        "score": value,
                        "reset_seed": reset,
                        "instruction": s.get("instruction"),
                    },
                    setup=made_by,
                )
            )
    return rows


_TRUE, _FALSE = {"1", "true", "yes"}, {"0", "false", "no"}


def import_csv(
    path: Path, run: str, policy: str = "", env: str = "csv", default_task: str = "task"
) -> list[store.Episode]:
    """Rows from a per-episode CSV: a `success` column (1/0, true/false, yes/no), and optionally
    `seed` or `episode` (pairs runs; the row index when absent), `task`, `axis`, `severity`,
    `label` and `steps`. Headers match in any case. Episodes pair across two files by (task,
    seed), as everywhere in relia, so two row-aligned files without seeds pair row by row."""
    import csv

    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        try:
            return _csv_rows(path, reader, run, policy, env, default_task)
        except csv.Error as exc:  # e.g. a field over csv's size limit
            line = reader.line_num + 1
            raise ValueError(f"{path} row {line}: not a readable CSV ({exc})") from None


def _csv_rows(path, reader, run, policy, env, default_task) -> list[store.Episode]:
    cols: dict[str, str] = {}
    for c in reader.fieldnames or []:
        name = (c or "").strip().lower()
        if name in cols:
            raise ValueError(f"{path} has two '{name}' columns (headers match in any case)")
        cols[name] = c
    if "success" not in cols:
        raise ValueError(f"{path} needs a 'success' column; it has {', '.join(cols) or 'none'}")
    seed_col = cols.get("seed") or cols.get("episode")
    made_by = {"source": "csv"}
    rows, seen = [], {}
    for i, row in enumerate(reader):
        line = i + 2  # the header is line 1

        def get(name, default=None, row=row):
            col = cols.get(name)
            v = (row.get(col) or "").strip() if col else ""
            return v if v else default

        ok = get("success", "").lower()
        if ok not in _TRUE | _FALSE:
            raise ValueError(f"{path} row {line}: success must be 1/0, true/false or yes/no, "
                             f"got {get('success', '')!r}")  # fmt: skip
        try:
            seed = int((row.get(seed_col) or "").strip()) if seed_col else i
            severity = float(get("severity", "0"))
            steps = int(get("steps", "0"))
            if not math.isfinite(severity):
                raise ValueError(f"severity {severity}")
            if steps < 0:
                raise ValueError(f"steps {steps}")
        except ValueError as exc:
            raise ValueError(
                f"{path} row {line}: seed/episode and steps must be whole numbers (steps 0 or "
                f"more) and "
                f"severity a number ({exc})"
            ) from None
        success = ok in _TRUE
        task, axis = get("task", default_task), get("axis", "baseline")
        key = (task, seed, axis, severity)
        if key in seen:  # pairs would match arbitrary rows
            raise ValueError(
                f"{path} rows {seen[key]} and {line} are both {task} seed {seed} at "
                f"{axis} {severity:g}: each (task, seed, cell) may appear once"
            )
        seen[key] = line
        rows.append(
            store.Episode(
                run=run,
                policy=policy or run,
                env=env,
                task=task,
                seed=seed,
                axis=axis,
                severity=severity,
                success=success,
                steps=steps,
                rewards=[],
                label=None if success else get("label"),
                setup=dict(made_by),
            )
        )
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows

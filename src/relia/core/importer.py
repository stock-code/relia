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
import re
from collections import Counter
from pathlib import Path

from relia.core import store
from relia.core.axes import ENVS
from relia.core.check import LANGUAGE_POLICIES
from relia.core.completeness import UNKNOWN, completeness, note_missing

ABSENT = "missing from the file"
NO_OUTCOME = "recorded no outcome"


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
    planned = (info.get("overall") or {}).get("n_episodes")
    if isinstance(planned, int) and planned > len(rows):
        note_missing(rows, {"counted in its summary but not listed": planned - len(rows)})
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
    rows, left_out = [], []
    each = max(len(s["epochs"]) for s in d["samples"])  # every scene gets the same epochs
    for s in d["samples"]:
        first, lost = len(rows), Counter()
        lost[ABSENT] = each - len(s["epochs"])
        reasons = s.get("termination_reasons") or []
        events = s.get("events") or []
        for epoch, scores in enumerate(s["epochs"]):
            value = scores.get(name) if scores else None
            if value is None:  # abstained, or the trial errored
                if not scores:
                    lost["ended in an error"] += 1
                elif name in scores:  # not there: a scene with rubrics of its own
                    lost["got no score"] += 1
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
                    score=_unit_score(value),
                    params={
                        "score": value,
                        "reset_seed": reset,
                        "instruction": s.get("instruction"),
                    },
                    setup=made_by,
                )
            )
        left_out.append((rows[first:], lost))
    for scene, lost in left_out:
        note_missing(scene or rows, lost)  # a scene with no scored trial: on the run's rows
    if d.get("status") in ("started", "cancelled", "error"):  # whole scenes may be absent too
        note_missing(rows, {UNKNOWN: 1})
    return rows


def _unit_score(v) -> float | None:
    """A value kept as the row's partial credit when it is a number in [0, 1]; else None."""
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return float(v) if 0.0 <= v <= 1.0 else None


_TRUE, _FALSE = {"1", "true", "yes"}, {"0", "false", "no"}


def import_csv(
    path: Path, run: str, policy: str = "", env: str = "csv", default_task: str = "task"
) -> list[store.Episode]:
    """Rows from a per-episode CSV: a `success` column (1/0, true/false, yes/no), and optionally
    `seed` or `episode` (pairs runs; the row index when absent), `task`, `axis`, `severity`,
    `label`, `steps` and `score` (partial credit from 0 to 1). Headers match in any case.
    Episodes pair across two files by (task, seed), as everywhere in relia, so two row-aligned
    files without seeds pair row by row."""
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
        score = None
        if get("score") is not None:
            try:
                score = float(get("score"))
            except ValueError:
                score = math.nan
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{path} row {line}: score must be a number from 0 to 1, got "
                                 f"{get('score')!r}")  # fmt: skip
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
                score=score,
                setup=dict(made_by),
            )
        )
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


# AI2 vla-evaluation-harness (v0.10): a recording SQLite, or the <benchmark>_aggregate.json that
# `vla-eval export` writes from it. Rows are read the way the harness's own export reads them:
# per (task, episode, task index) the last committed row wins, skipped episodes are dropped, and an
# episode that ended in an error counts as a failure (the harness counts it in its success rate).
VLA_EVAL_SUFFIXES = (".sqlite", ".sqlite3", ".db")
_VLA_EVAL_LAST = """
    SELECT task_name, episode_id, status, metrics, steps, context, failure_reason
    FROM episode_results
    WHERE rowid IN (
        SELECT MAX(rowid) FROM episode_results WHERE eval_id = ?
        GROUP BY task_name, episode_id, json_extract(context, '$.task_idx'),
                 CASE WHEN json_extract(context, '$.task_idx') IS NULL THEN rowid END
    ) AND status IS NOT 'skipped'
    ORDER BY task_name, episode_id, rowid
"""


def is_vla_eval(path: Path) -> bool:
    """True for a vla-evaluation-harness recording database or aggregate JSON."""
    path = Path(path)
    if path.is_dir():
        return False
    if path.suffix.lower() in VLA_EVAL_SUFFIXES:
        try:
            with path.open("rb") as f:
                return f.read(16) == b"SQLite format 3\x00"
        except OSError:
            return False
    if path.suffix.lower() != ".json":
        return False
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and isinstance(d.get("tasks"), list) and "benchmark" in d


def import_vla_eval(
    path: Path, run: str, policy: str | None = None, benchmark: str | None = None
) -> tuple[list[store.Episode], list[str]]:
    """Rows and warnings for a vla-evaluation-harness recording (.sqlite) or aggregate JSON.

    Pairing is by task and episode id (the row's task and seed). A failed episode keeps the
    harness's failure reason as its label ("error: <reason>"); plain failures stay unlabelled.
    Raises ValueError for an unreadable file, several benchmarks and none named, or no episodes.
    """
    path = Path(path)
    if path.suffix.lower() in VLA_EVAL_SUFFIXES:
        bench, meta, eps, unfinished = _vla_eval_sqlite(path, benchmark)
    else:
        d = json.loads(path.read_text())
        bench, meta = str(d.get("benchmark")), d
        if benchmark and benchmark != bench:
            raise ValueError(f"no benchmark {benchmark!r} in this file; it has {bench}")
        eps = [
            (str(t.get("task") or "_unknown"), e) for t in d["tasks"] for e in t.get("episodes", [])
        ]
        unfinished = len(d.get("queue_unfinished") or []) if d.get("partial") else 0
        if d.get("partial") and not unfinished:
            unfinished = -1  # partial, count unknown
    if not eps:
        raise ValueError(f"no finished episodes for {bench} in this file: did the run start?")
    rows = _vla_eval_rows(eps, run, policy or "unknown", bench, meta, bool(unfinished))
    notes = []
    errors = sum(1 for e in rows if e.label)
    if errors:
        notes.append(
            f"{errors} episode{'s' * (errors != 1)} ended in an error "
            f"({', '.join(sorted({e.label[7:] for e in rows if e.label}))}) and count as "
            "failures, as the harness counts them"
        )
    if unfinished:
        note_missing(rows, {"never finished": unfinished} if unfinished > 0 else {UNKNOWN: 1})
        what = f"{unfinished} work item{'s' * (unfinished != 1)}" if unfinished > 0 else "work"
        notes.append(
            f"partial run: {what} unfinished, so these rows cover only the episodes that "
            "finished; rerun with the same --eval-id to complete it before comparing"
        )
    return rows, notes


def _vla_eval_sqlite(path: Path, benchmark: str | None):
    import sqlite3

    try:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ValueError(f"{path}: can't open the database: {exc}") from None
    try:
        evals = [
            (eid, safe, json.loads(m or "{}"))
            for eid, safe, m in con.execute(
                "SELECT eval_id, safe_name, metadata FROM eval_metadata"
            )
        ]
        names = sorted(str(m.get("benchmark") or safe) for _, safe, m in evals)
        if benchmark:
            pick = [e for e in evals if benchmark in (e[0], e[1], e[2].get("benchmark"))]
            if not pick:
                raise ValueError(f"no benchmark {benchmark!r} in this recording; it has "
                                 + (", ".join(names) or "none"))  # fmt: skip
        elif len(evals) > 1:
            raise ValueError(
                "this recording has several benchmarks: " + ", ".join(names)
                + "; pick one with --benchmark"
            )  # fmt: skip
        else:
            pick = evals
        if not pick:
            raise ValueError("no benchmark recorded in this file (eval_metadata is empty)")
        eval_id, safe, meta = pick[0]
        eps = []
        for task, ep, status, metrics, steps, ctx, reason in con.execute(
            _VLA_EVAL_LAST, (eval_id,)
        ):
            e = {"episode_id": ep, "status": status, "metrics": json.loads(metrics or "{}"),
                 "steps": steps, **json.loads(ctx or "{}")}  # fmt: skip
            if reason:
                e["failure_reason"] = reason
            eps.append((str(task or "_unknown"), e))
        unfinished = _vla_eval_unfinished(con, eval_id)
    except sqlite3.Error as exc:
        raise ValueError(f"{path}: not a vla-evaluation-harness recording ({exc})") from None
    finally:
        con.close()
    return str(meta.get("benchmark") or safe), {**meta, "eval_id": eval_id}, eps, unfinished


def _vla_eval_unfinished(con, eval_id: str) -> int:
    """Work items no shard finished, or -1 when shards say incomplete but kept no queue."""
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "work_queue" in tables:
        done, total = con.execute(
            "SELECT COALESCE(SUM(done), 0), COUNT(*) FROM work_queue WHERE eval_id = ?", (eval_id,)
        ).fetchone()
        if total:
            return int(total) - int(done)
    if "eval_shards" in tables:
        shards = con.execute(
            "SELECT num_shards, complete FROM eval_shards WHERE eval_id = ?", (eval_id,)
        ).fetchall()
        if shards and (len(shards) < max(s[0] for s in shards) or not all(s[1] for s in shards)):
            return -1
    return 0


def _vla_eval_ok(e: dict, task: str) -> bool:
    m = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
    v = m.get("success")
    if isinstance(v, bool | int | float):
        return bool(v >= 1) if not isinstance(v, bool) else v
    if e.get("status") is None and not e.get("failure_reason"):
        # an aggregate episode keeps no status: without metrics.success there is no outcome
        raise ValueError(
            f"episode {e.get('episode_id')} of {task!r} has no success metric "
            f"(metrics: {', '.join(m) or 'none'}), so its outcome can't be read"
        )
    return e.get("status") == "success" and not e.get("failure_reason")


def _vla_eval_rows(eps, run, policy, bench, meta, partial) -> list[store.Episode]:
    # one name used by two task indices would pair unrelated tasks: name them apart
    idx: dict[str, set] = {}
    for task, e in eps:
        idx.setdefault(task, set()).add(e.get("task_idx"))
    seed = ((meta.get("config") or {}).get("params") or {}).get("seed")
    setup = {"source": "vla-evaluation-harness", "benchmark": bench,
             "harness_version": meta.get("harness_version"), "eval_id": meta.get("eval_id"),
             "eval_seed": seed, "partial": partial}  # fmt: skip
    rows, seen = [], set()
    for task, e in eps:
        name = f"{task}#{e.get('task_idx')}" if len(idx[task]) > 1 else task
        key = (name, e.get("episode_id"))
        if key in seen:
            raise ValueError(f"episode {key[1]} of {name!r} appears twice: can't pair it")
        seen.add(key)
        ok = _vla_eval_ok(e, name)
        reason = e.get("failure_reason")
        rows.append(
            store.Episode(
                run=run,
                policy=policy,
                env=bench,
                task=name,
                seed=int(e["episode_id"]),
                axis="baseline",
                severity=0.0,
                success=ok,
                steps=int(e.get("steps") or 0),
                rewards=[],
                label=f"error: {reason}" if reason and not ok else None,
                score=_unit_score(
                    (e.get("metrics") or {}).get("success")
                    if isinstance(e.get("metrics"), dict)
                    else None
                ),
                params={"task_idx": e.get("task_idx")},
                setup=setup,
            )
        )
    return rows


# NVIDIA IsaacLab-Arena: per-episode JSONL records appended by its EpisodeRecorderManager, in
# episode_results[_rebuild<N>][_rank<M>].jsonl, one file per job folder (report/ holds its own
# generated pages). Each record: job_name, env_id, episode_in_env, seed, success (null when the
# task has no success term), episode_length, and term outputs such as progress.overall_score in
# [0, 1]. Pairing: (task, rebuild, rank, env_id, episode_in_env), as Arena's own report keys them.
ARENA_FILE = re.compile(r"^episode_results(?:_rebuild(\d+))?(?:_rank(\d+))?\.jsonl$")


def arena_files(path: Path) -> list[Path]:
    """The IsaacLab-Arena results files at `path` (one file, or every one under a folder outside
    its generated report/ pages); [] when it isn't IsaacLab-Arena output."""
    path = Path(path)
    if path.is_file():
        return [path] if ARENA_FILE.match(path.name) else []
    if not path.is_dir() or (path / "episodes.jsonl").exists():
        return []
    return sorted(
        f for f in path.rglob("*.jsonl")
        if ARENA_FILE.match(f.name) and f.relative_to(path).parts[0] != "report"
    )  # fmt: skip


def _int(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def import_isaaclab_arena(
    path: Path, run: str, policy: str | None = None
) -> tuple[list[store.Episode], list[str]]:
    """Rows and notes for IsaacLab-Arena results. Raises ValueError for a line that isn't a JSON
    record with integer env_id and episode_in_env, an episode recorded twice, or no outcomes."""
    path = Path(path)
    root = path if path.is_dir() else path.parent
    files = arena_files(path)
    if not files:
        raise ValueError(f"{path}: no IsaacLab-Arena episode_results*.jsonl files")
    rows, seen, no_outcome, bad_score, seeds = [], set(), 0, 0, set()
    lost: dict[str, Counter] = {}
    for f in files:
        rebuild, rank = (int(g) if g else None for g in ARENA_FILE.match(f.name).groups())
        rebuild = rebuild or 0
        folder = str(f.parent.relative_to(root)) if f.parent != root else ""
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{f}:{n}"
            try:
                r = json.loads(line)
            except ValueError:
                raise ValueError(f"{where}: not a JSON record") from None
            if not isinstance(r, dict):
                raise ValueError(f"{where}: not a JSON object")
            env_id, ep = _int(r.get("env_id")), _int(r.get("episode_in_env"))
            if env_id is None or ep is None or env_id < 0 or ep < 0:
                raise ValueError(f"{where}: needs integer env_id and episode_in_env")
            job = r.get("job_name")
            task = job if isinstance(job, str) and job else folder or "(ungrouped)"
            key = (task, rebuild, rank, env_id, ep)
            if key in seen:
                raise ValueError(
                    f"{where}: episode {ep} of env {env_id} ({task}) appears twice: can't pair it"
                )
            seen.add(key)
            ok = r.get("success")
            if not isinstance(ok, bool):
                no_outcome += 1
                lost.setdefault(task, Counter())[NO_OUTCOME] += 1
                continue
            progress = r.get("progress") if isinstance(r.get("progress"), dict) else {}
            raw = progress.get("overall_score")
            score = _unit_score(raw)
            bad_score += raw is not None and score is None
            if r.get("seed") is not None:
                seeds.add(r.get("seed"))
            length = _int(r.get("episode_length"))
            rows.append(
                store.Episode(
                    run=run, policy=policy or "unknown", env="isaaclab-arena", task=task,
                    seed=_arena_seed(rebuild, rank, env_id, ep, where), axis="baseline",
                    severity=0.0, success=ok, steps=length or 0, rewards=[], score=score,
                    params={"rebuild_index": rebuild, "rank_index": rank, "env_id": env_id,
                            "episode_in_env": ep},
                    setup={"source": "isaaclab-arena", "eval_seed": r.get("seed"),
                           "instruction": r.get("language_instruction")},
                )
            )  # fmt: skip
    if not rows:
        what = f"{no_outcome} episodes recorded no success outcome" if no_outcome else "no episodes"
        raise ValueError(f"{path}: {what} (is a success term configured?): nothing to compare")
    envs: dict[tuple, list[int]] = {}
    for *env, ep in seen:  # an env numbers its episodes from 0: a gap is one with no record
        envs.setdefault(tuple(env), []).append(ep)
    for (task, *_), eps in envs.items():
        lost.setdefault(task, Counter())[ABSENT] += max(eps) + 1 - len(eps)
    for task, why in lost.items():
        scored = [e for e in rows if e.task == task]
        if not scored:  # a job with no success term: nothing to miss there, and the note says so
            why.pop(NO_OUTCOME, None)
        note_missing(scored or rows, why)
    notes = []
    if no_outcome:
        many = no_outcome != 1
        notes.append(
            f"{no_outcome} episode{'s' * many} recorded no success outcome (null) and "
            f"{'are' if many else 'is'} left out"
        )
    if bad_score:
        notes.append(
            f"{bad_score} progress.overall_score value{'s' * (bad_score != 1)} outside [0, 1] "
            "or not a number: those episodes count by success only"
        )
    if len(seeds) > 1:
        notes.append(f"several seeds in one run ({', '.join(map(str, sorted(seeds, key=str)))})")
    return rows, notes


def _arena_seed(rebuild: int, rank: int | None, env_id: int, ep: int, where: str) -> int:
    """One integer per (rebuild, rank, env, episode): the pairing key two runs share."""
    if ep >= 100_000 or env_id >= 100_000 or rebuild >= 1000 or (rank or 0) >= 999:
        raise ValueError(f"{where}: an index too large to pair on")
    part = 0 if rank is None else rank + 1
    return ((rebuild * 1000 + part) * 100_000 + env_id) * 100_000 + ep


def _source(path: Path) -> str | None:
    """Which reader a path needs: None for relia's own rows (episodes.jsonl, or a folder of it)."""
    if arena_files(path):
        return "isaaclab-arena"
    if path.is_dir():
        if (path / "episodes.jsonl").exists() or not (path / "eval_info.json").exists():
            return None
        return "lerobot-eval"
    if not path.is_file():
        return None  # missing: store.read says so
    if path.suffix.lower() == ".csv":
        return "csv"
    if is_vla_eval(path):
        return "vla-eval"
    if is_inspect_robots_log(path):
        return "inspect-robots"
    if path.suffix.lower() == ".json":
        if path.name == "eval_info.json":
            return "lerobot-eval"
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            d = None
        if isinstance(d, dict) and ("per_task" in d or "per_episode" in d):
            return "lerobot-eval"
        raise ValueError(
            f"{path}: not a file relia reads (rows, lerobot-eval eval_info.json, an "
            "inspect-robots log, a vla-evaluation-harness aggregate or recording, or a CSV)"
        )
    return None


def _stem(path: Path) -> list[str]:
    """A path's name parts, nearest first, for naming a run: a folder or file stem, with
    eval_info.json and episodes.jsonl named by their folder."""
    parts = list(path.parts)
    if parts and path.name in ("eval_info.json", "episodes.jsonl"):
        parts.pop()
    if parts and not path.is_dir() and parts[-1] == path.name:
        parts[-1] = path.stem
    return [p for p in reversed(parts) if p not in ("", "/", ".")] or [str(path)]


def run_names(paths: list[Path]) -> list[str]:
    """A short, distinct run name per path: its folder or file name, with parent folders added
    only where two names would otherwise clash (old/eval, new/eval); the same path twice gets #2."""
    stems = [_stem(Path(p)) for p in paths]
    depth = [1] * len(stems)
    for _ in range(max(len(s) for s in stems) if stems else 0):
        names = ["/".join(reversed(s[:d])) for s, d in zip(stems, depth, strict=True)]
        clash = {n for n in names if names.count(n) > 1}
        if not clash:
            break
        depth = [
            d + (n in clash and d < len(s)) for s, d, n in zip(stems, depth, names, strict=True)
        ]
    names = ["/".join(reversed(s[:d])) for s, d in zip(stems, depth, strict=True)]
    out, seen = [], {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return out


def other_notes(notes: list[str], rows: list[store.Episode]) -> list[str]:
    """A reader's notes without the ones relia.core.completeness says in full from its ROWS."""
    known = completeness(rows)["reasons"].get(NO_OUTCOME)

    def said(note: str) -> bool:
        same = note.startswith(f"{known} episode") and "recorded no success outcome" in note
        return same or note.startswith("partial run:")

    return [n for n in notes if not said(n)]


def load_rows(path: Path, run: str | None = None) -> tuple[list[store.Episode], list[str]]:
    """Rows and notes for compare, gate, report and drift: relia's own rows as they are, or an
    evaluation output read the way `relia import` reads it, named `run` (default: its name).

    lerobot-eval output gets the run name as its policy, and seeds from the file, else from
    lerobot's default --seed 1000 (with a note). Raises ValueError for a file relia doesn't
    read, a multi-benchmark recording, or an evaluation output with no episodes; store.read's
    errors (a missing path, a bad rows file) pass through.
    """
    path = Path(path)
    source = _source(path)
    if source is None:
        return store.read(path), []
    run = run or run_names([path])[0]
    notes: list[str] = []
    if source == "csv":
        eps = import_csv(path, run)
    elif source == "inspect-robots":
        eps = import_inspect_robots(path, run)
    elif source == "isaaclab-arena":
        eps, notes = import_isaaclab_arena(path, run)
    elif source == "vla-eval":
        try:
            eps, notes = import_vla_eval(path, run)
        except ValueError as e:
            if "several benchmarks" in str(e):
                raise ValueError(
                    f"{path}: {e}; import it first: relia import {path} --benchmark <name> "
                    "--name <run> --out <dir>"
                ) from None
            raise
    else:
        info, _ = _read(path)
        if "per_task" not in info:
            raise ValueError(
                f"{path}: this eval_info.json names no tasks; import it with relia import "
                "--task <name> --policy <p> --env <env> --out <dir>"
            )
        eps = import_eval(path, run, run, "lerobot-eval")
        if any(ep.get("seed") is None for _, _, t in _tasks(info, None) for ep in t):
            for e in eps:
                e.params["seed_assumed"] = True  # compare says pairing is by episode order
            notes.append(
                f"{run}: lerobot-eval recorded no seeds, so episode i is taken as seed 1000 + i "
                "(lerobot's default --seed); for another --seed, use relia import --seed"
            )
    if not eps:
        raise ValueError(f"no episodes in {path}: did the run finish?")
    return eps, other_notes(notes, eps)

"""Tester: relia import reads AI2 vla-evaluation-harness results: the recording SQLite (its
schema as of v0.10) and the exported <benchmark>_aggregate.json. Episodes pair by task and
episode id; retries keep the last row, skipped episodes are dropped and errored ones count as
failures (as the harness counts them); unfinished work is warned about."""

import json
import sqlite3

import pytest

from relia.cli import main
from relia.core import store
from relia.core.importer import import_vla_eval, is_vla_eval

SCHEMA = """
CREATE TABLE run_metadata (singleton INTEGER PRIMARY KEY, eval_id TEXT NOT NULL, config TEXT);
CREATE TABLE eval_metadata (eval_id TEXT PRIMARY KEY, safe_name TEXT NOT NULL, metadata TEXT);
CREATE TABLE eval_shards (eval_id TEXT, shard_id INTEGER, num_shards INTEGER, complete INTEGER,
  PRIMARY KEY (eval_id, shard_id));
CREATE TABLE episode_results (sid TEXT NOT NULL, eid TEXT NOT NULL, eval_id TEXT NOT NULL,
  task_name TEXT, episode_id INTEGER, status TEXT, metrics TEXT, steps INTEGER,
  elapsed_sec REAL, context TEXT, jsonl_path TEXT, failure_reason TEXT, failure_detail TEXT,
  PRIMARY KEY (sid, eid));
CREATE TABLE work_queue (eval_id TEXT NOT NULL, item INTEGER NOT NULL, task_idx INTEGER NOT NULL,
  shard_id INTEGER, done INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (eval_id, item));
"""


def _db(path, benchmarks=("libero_spatial",), queue_done=True):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for b in benchmarks:
        meta = {"benchmark": b, "harness_version": "0.10.0", "metric_keys": {"success": "mean"},
                "config": {"params": {"seed": 7}}}  # fmt: skip
        con.execute("INSERT INTO eval_metadata VALUES (?, ?, ?)", (f"run-{b}", b, json.dumps(meta)))
        con.execute("INSERT INTO eval_shards VALUES (?, 0, 1, 1)", (f"run-{b}",))
        con.execute("INSERT INTO work_queue VALUES (?, 0, 0, 0, ?)", (f"run-{b}", int(queue_done)))
    return con


def _ep(con, eid, task, ep, status, ok=None, reason=None, task_idx=0, eval_id="run-libero_spatial"):
    metrics = {} if ok is None else {"success": ok}
    con.execute(
        "INSERT INTO episode_results VALUES (?, ?, ?, ?, ?, ?, ?, 50, 1.0, ?, NULL, ?, NULL)",
        ("s0", eid, eval_id, task, ep, status, json.dumps(metrics),
         json.dumps({"task_idx": task_idx}), reason),
    )  # fmt: skip


def _sample(tmp_path, **kw):
    path = tmp_path / "recording-run.sqlite"
    con = _db(path, **kw)
    _ep(con, "a", "pick bowl", 0, "fail", False)  # retried below: the last row wins
    _ep(con, "b", "pick bowl", 0, "success", True)
    _ep(con, "c", "pick bowl", 1, "fail", False)
    _ep(con, "d", "pick bowl", 2, "skipped")  # not counted
    _ep(con, "e", "open drawer", 0, "error", False, reason="server_timeout")  # a failure
    _ep(con, "f", "open drawer", 1, "success", True)
    con.commit()
    con.close()
    return path


def test_sqlite_rows_keep_the_last_retry_drop_skipped_and_count_errors_as_failures(tmp_path):
    rows, notes = import_vla_eval(_sample(tmp_path), "run-a")
    got = sorted((r.task, r.seed, r.success, r.label) for r in rows)
    assert got == [
        ("open drawer", 0, False, "error: server_timeout"),
        ("open drawer", 1, True, None),
        ("pick bowl", 0, True, None),
        ("pick bowl", 1, False, None),
    ]
    assert all(r.env == "libero_spatial" and r.run == "run-a" for r in rows)
    assert rows[0].setup["source"] == "vla-evaluation-harness"
    assert any("1 episode ended in an error" in n for n in notes)
    assert not any("unfinished" in n for n in notes)


def test_sqlite_with_unfinished_work_is_warned_about(tmp_path):
    rows, notes = import_vla_eval(_sample(tmp_path, queue_done=False), "r")
    assert len(rows) == 4 and any("unfinished" in n and "1 work item" in n for n in notes)


def test_sqlite_with_several_benchmarks_needs_one_named(tmp_path):
    path = tmp_path / "rec.sqlite"
    con = _db(path, benchmarks=("libero_spatial", "libero_goal"))
    _ep(con, "a", "t", 0, "success", True, eval_id="run-libero_spatial")
    _ep(con, "b", "t", 0, "fail", False, eval_id="run-libero_goal")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="libero_goal, libero_spatial"):
        import_vla_eval(path, "r")
    rows, _ = import_vla_eval(path, "r", benchmark="libero_goal")
    assert [(r.env, r.success) for r in rows] == [("libero_goal", False)]
    with pytest.raises(ValueError, match="no benchmark 'calvin'"):
        import_vla_eval(path, "r", benchmark="calvin")


def test_two_tasks_with_one_name_stay_apart(tmp_path):
    path = tmp_path / "rec.sqlite"
    con = _db(path)
    _ep(con, "a", "pick", 0, "success", True, task_idx=3)
    _ep(con, "b", "pick", 0, "fail", False, task_idx=4)
    con.commit()
    con.close()
    rows, _ = import_vla_eval(path, "r")
    assert sorted((r.task, r.success) for r in rows) == [("pick#3", True), ("pick#4", False)]


def test_no_episodes_is_refused(tmp_path):
    path = tmp_path / "rec.sqlite"
    con = _db(path)
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="no finished episodes"):
        import_vla_eval(path, "r")


def _aggregate(tmp_path, partial=False):
    body = {
        "benchmark": "simpler_widowx", "harness_version": "0.10.0", "eval_id": "x",
        "tasks": [
            {"task": "put carrot", "episodes": [
                {"episode_id": 0, "metrics": {"success": True}, "task_idx": 0},
                {"episode_id": 1, "metrics": {"success": False}, "task_idx": 0,
                 "failure_reason": "env_crash"},
            ]},
            {"task": "stack cube", "episodes": [{"episode_id": 0, "metrics": {"success": 1.0}}]},
        ],
    }  # fmt: skip
    if partial:
        body["partial"] = True
    path = tmp_path / "simpler_widowx_aggregate.json"
    path.write_text(json.dumps(body))
    return path


def test_aggregate_json_rows(tmp_path):
    rows, notes = import_vla_eval(_aggregate(tmp_path), "r")
    got = sorted((r.task, r.seed, r.success, r.label) for r in rows)
    assert got == [
        ("put carrot", 0, True, None),
        ("put carrot", 1, False, "error: env_crash"),
        ("stack cube", 0, True, None),
    ]
    assert all(r.env == "simpler_widowx" for r in rows)
    assert not any("partial" in n for n in notes)


def test_partial_aggregate_is_warned_about(tmp_path):
    _, notes = import_vla_eval(_aggregate(tmp_path, partial=True), "r")
    assert any("partial" in n for n in notes)


def test_detection(tmp_path):
    assert is_vla_eval(_sample(tmp_path))
    assert is_vla_eval(_aggregate(tmp_path))
    other = tmp_path / "eval_info.json"
    other.write_text(json.dumps({"per_task": []}))
    assert not is_vla_eval(other)
    junk = tmp_path / "x.sqlite"
    junk.write_text("not a database")
    assert not is_vla_eval(junk)


def test_cli_imports_sqlite_and_compares(tmp_path, capsys):
    db = _sample(tmp_path)
    assert main(["import", str(db), "--name", "a", "--out", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert "Imported 4 episodes from 2 tasks (2 succeeded)" in out
    assert "error" in out
    assert len(store.read(tmp_path / "a" / "episodes.jsonl")) == 4
    agg = _aggregate(tmp_path)
    assert main(["import", str(agg), "--name", "b", "--out", str(tmp_path / "b")]) == 0
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "a")]) in (0, 1)


def test_cli_ambiguous_benchmark_exits_2(tmp_path, capsys):
    path = tmp_path / "rec.sqlite"
    con = _db(path, benchmarks=("a_bench", "b_bench"))
    con.commit()
    con.close()
    assert main(["import", str(path), "--name", "r", "--out", str(tmp_path / "o")]) == 2
    assert "--benchmark" in capsys.readouterr().out
    assert (
        main(
            [
                "import",
                str(path),
                "--name",
                "r",
                "--out",
                str(tmp_path / "o"),
                "--benchmark",
                "a_bench",
            ]
        )
        == 2
    )  # fmt: skip  (no episodes in it)


def test_cli_corrupt_sqlite_exits_2(tmp_path, capsys):
    bad = tmp_path / "recording-x.sqlite"
    bad.write_bytes(b"SQLite format 3\x00" + b"\x00" * 50)
    assert main(["import", str(bad), "--name", "r", "--out", str(tmp_path / "o")]) == 2


def test_aggregate_without_a_success_metric_is_refused_not_read_as_failures(tmp_path):
    body = {"benchmark": "calvin", "tasks": [
        {"task": "t", "episodes": [{"episode_id": 0, "metrics": {"chain_len": 3}}]}]}  # fmt: skip
    path = tmp_path / "calvin_aggregate.json"
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="no success"):
        import_vla_eval(path, "r")


def _aggregate_body(tmp_path, name, **changes):
    body = {"benchmark": "simpler_widowx", "harness_version": "0.10.0", "eval_id": "x",
            "tasks": [{"task": "put carrot", "episodes": [
                {"episode_id": 0, "metrics": {"success": True}}]}]}  # fmt: skip
    body.update(changes)
    path = tmp_path / name / "simpler_widowx_aggregate.json"
    path.parent.mkdir()
    path.write_text(json.dumps(body))
    return import_vla_eval(path, name)[0]


def test_two_runs_differ_only_by_eval_id_report_no_setup_change(tmp_path):
    from relia.core import setup

    a = _aggregate_body(tmp_path, "a", eval_id="eval-1111")
    b = _aggregate_body(tmp_path, "b", eval_id="eval-2222")
    assert setup.differences(a, b) == []


@pytest.mark.parametrize(
    "change", [{"harness_version": "0.11.0"}, {"benchmark": "libero_10"}, {"partial": True}]
)
def test_a_real_setup_change_between_two_runs_is_still_flagged(tmp_path, change):
    from relia.core import setup

    a = _aggregate_body(tmp_path, "a", eval_id="eval-1111")
    b = _aggregate_body(tmp_path, "b", eval_id="eval-2222", **change)
    (key,) = change
    assert [d for d in setup.differences(a, b) if d.startswith(key)], setup.differences(a, b)

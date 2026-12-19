"""compare --json with --by-task and --sequential: the same numbers the text prints, as JSON."""

import json
import random
from dataclasses import replace

import pytest
from test_report import ep, make_run

from relia.cli import main
from relia.core import store
from relia.core.report import per_task_verdicts


def _suite(tmp_path, name, p_by_task, seed, n=60, starts=None):
    rng = random.Random(seed)
    eps = []
    for task, p in p_by_task.items():
        for i in range(n):
            e = ep(name, 1000 + i, ok=rng.random() < p, task=task)
            eps.append(replace(e, params={"start": i % starts}) if starts else e)
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f, eps


def _json(capsys, argv, code=0):
    assert main(argv) == code
    return json.loads(capsys.readouterr().out)


def test_by_task_json_matches_the_table(tmp_path, capsys):
    fa, a = _suite(tmp_path, "a", {"t1": 0.5, "t2": 0.9, "t3": 0.7}, 1)
    fb, b = _suite(tmp_path, "b", {"t1": 0.95, "t2": 0.9, "t3": 0.2}, 2)
    out = _json(capsys, ["compare", str(fa), str(fb), "--by-task", "--json"])
    assert out["mode"] == "by_task" and out["correction"] == "bonferroni"
    assert (out["run_a"], out["run_b"]) == ("a", "b")
    rows = per_task_verdicts(a, b)
    assert [t["task"] for t in out["tasks"]] == [r.task for r in rows]
    for t, r in zip(out["tasks"], rows, strict=True):
        assert (t["n"], t["k_a"], t["k_b"], t["verdict"]) == (r.n, r.a_ok, r.b_ok, r.verdict)
        assert t["diff_ci"] == [r.lo, r.hi]
        assert t["diff"] == pytest.approx((r.b_ok - r.a_ok) / r.n)
    assert "notices" in out and "setup_differs" in out


def test_by_task_json_with_no_shared_task_is_an_error(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": 0.5}, 1)
    fb, _ = _suite(tmp_path, "b", {"t2": 0.5}, 2)
    out = _json(capsys, ["compare", str(fa), str(fb), "--by-task", "--json"], code=2)
    assert out["verdict"] == "error"


def test_sequential_json(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    out = _json(capsys, ["compare", str(fa), str(fb), "--sequential", "--json"])
    assert out["mode"] == "sequential" and out["verdict"] == "B better"
    assert out["pairs_used"] == out["pairs_total"] == 200
    assert 0 < out["stopped_at"] <= 200 and out["e_value"] >= 20
    assert out["repeat_note"] is None and out["sentence"].startswith("act_replan50 is better")


def test_sequential_json_says_when_starting_states_repeat(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": 0.5}, 1, n=40, starts=10)
    fb, _ = _suite(tmp_path, "b", {"t1": 0.6}, 2, n=40, starts=10)
    out = _json(capsys, ["compare", str(fa), str(fb), "--sequential", "--json"])
    assert (out["pairs_used"], out["pairs_total"]) == (10, 40)
    assert "first 10 of the 40" in out["repeat_note"]


def test_sequential_json_without_shared_seeds_is_an_error(tmp_path, capsys):
    fa, a = make_run(tmp_path, "a", 0.6, [], n=20)
    f = tmp_path / "b" / "episodes.jsonl"
    store.append(f, [replace(e, run="b", seed=e.seed + 500) for e in a])
    out = _json(capsys, ["compare", str(fa), str(f), "--sequential", "--json"], code=2)
    assert out["verdict"] == "error"


@pytest.mark.parametrize("as_json", [False, True])
def test_by_task_and_sequential_together_are_refused(tmp_path, capsys, as_json):
    fa, _ = make_run(tmp_path, "a", 0.6, [])
    argv = ["compare", str(fa), str(fa), "--by-task", "--sequential"]
    assert main(argv + (["--json"] if as_json else [])) == 2
    out, err = capsys.readouterr()
    if as_json:
        assert json.loads(out)["verdict"] == "error"
    else:
        assert "--by-task" in err

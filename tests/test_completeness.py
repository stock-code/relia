"""Episodes that were started or planned but have no result: relia says how many, and what the
rate would be if they had all failed, and never changes the recorded k/n. Complete runs say
nothing. (Isaac-GR00T #814: stopping at the first N finished episodes drops the slow failures.)"""

import json

import pytest
from test_import_inspect import _log
from test_import_isaaclab_arena import _rec, _write
from test_import_vla_eval import _aggregate, _sample

from relia.cli import main
from relia.core.completeness import completeness
from relia.core.demo import notices
from relia.core.importer import load_rows


def _arena(folder, records):
    return _write(folder / "pick_cube" / "episode_results.jsonl", records).parent.parent


def _even(folder, envs=4, each=5, ok=lambda e, i: (e + i) % 2 == 0, **kw):
    return _arena(folder, [_rec(e, i, ok(e, i), **kw) for i in range(each) for e in range(envs)])


def _lerobot(folder, counts, overall=None):
    folder.mkdir(parents=True)
    tasks = [{"task_group": "libero_goal", "task_id": t, "metrics": {
        "successes": [i % 2 == 0 for i in range(n)], "max_rewards": [0.0] * n,
        "sum_rewards": [0.0] * n}} for t, n in enumerate(counts)]  # fmt: skip
    info = {"per_task": tasks}
    if overall is not None:
        info["overall"] = {"n_episodes": overall}
    (folder / "eval_info.json").write_text(json.dumps(info))
    return folder


def _said(path):
    eps, _ = load_rows(path)
    return completeness(eps)


def test_complete_balanced_runs_say_nothing(tmp_path):
    runs = [
        _even(tmp_path / "arena"),
        _lerobot(tmp_path / "lerobot", [20] * 10, overall=200),
        _log(tmp_path, "inspect", {"a": [1.0, 0.0], "b": [1.0, 1.0]}),
        _aggregate(tmp_path),
        _sample(tmp_path),
    ]
    csv = tmp_path / "plain.csv"
    csv.write_text("task,seed,success\n" + "".join(f"t{i % 3},{i},1\n" for i in range(30)))
    for path in [*runs, csv]:
        c = _said(path)
        assert c["warnings"] == [] and c["missing"] == 0 and c["worst_case"] is None, (path, c)
        assert notices([load_rows(path)[0]]) == []


def test_a_quota_per_env_is_not_uneven(tmp_path):
    # 18 episodes over 4 envs with a fixed quota: 5, 5, 4, 4
    recs = [_rec(i % 4, i // 4, i % 3 == 0, episode_length=20 if i % 3 == 0 else 90)
            for i in range(18)]  # fmt: skip
    assert _said(_arena(tmp_path / "q", recs))["warnings"] == []


def test_arena_episodes_without_an_outcome_are_counted_and_bounded(tmp_path):
    recs = [_rec(e, i, True if i < 4 else None) for i in range(5) for e in range(4)]
    c = _said(_arena(tmp_path / "n", recs))
    assert (c["successes"], c["episodes"], c["missing"]) == (16, 16, 4)
    assert (c["worst_case"]["k"], c["worst_case"]["n"]) == (16, 20)
    (w,) = c["warnings"]
    assert "4 episodes have no result" in w and "16/16" in w and "16/20 (80%" in w


def test_arena_gaps_in_an_envs_episode_numbers_are_missing_episodes(tmp_path):
    recs = [_rec(e, i, True) for i in range(5) for e in range(4) if (e, i) not in {(1, 2), (3, 0)}]
    c = _said(_arena(tmp_path / "g", recs))
    assert c["missing"] == 2 and (c["worst_case"]["k"], c["worst_case"]["n"]) == (18, 20)
    assert "2 missing from the file" in c["warnings"][0]


def test_parallel_envs_that_stopped_unevenly_are_named_without_being_convicted(tmp_path):
    # as #814: successes end after 15 steps, failures after 45, stopped at the first 30 to finish
    recs, clock, count = [], [0] * 8, [0] * 8
    outcomes = iter([True, False, True, True, False] * 40)
    running = [next(outcomes) for _ in range(8)]
    while len(recs) < 30:
        e = min(range(8), key=lambda x: clock[x] + (15 if running[x] else 45))
        clock[e] += 15 if running[e] else 45
        recs.append(_rec(e, count[e], running[e], episode_length=15 if running[e] else 45))
        count[e] += 1
        running[e] = next(outcomes)
    c = _said(_arena(tmp_path / "u", recs))
    (w,) = c["warnings"]
    assert c["missing"] == 0 and c["uneven_envs"]["envs"] == 8, c
    assert "if the harness stopped" in w and "up to 7" in w and "15" in w and "45" in w
    assert c["worst_case"]["n"] == 37
    # as uneven, but failures are no slower than successes: nothing would be selected
    level = [{**r, "episode_length": 30} for r in recs]
    assert _said(_arena(tmp_path / "l", level))["warnings"] == []


def test_inspect_trials_that_errored_or_got_no_score_are_said(tmp_path):
    f = _log(tmp_path, "a", {"s0": [1.0, None, "error", 0.0], "s1": [1.0, 1.0]})
    c = _said(f)
    (w,) = c["warnings"]
    assert (c["successes"], c["episodes"], c["missing"]) == (3, 4, 4)
    assert "1 ended in an error" in w and "1 got no score" in w and "2 missing from the file" in w
    assert "3/4" in w and "3/8" in w


def test_a_cancelled_inspect_log_is_said_even_without_a_count(tmp_path):
    f = _log(tmp_path, "a", {"s0": [1.0, 0.0]})
    d = json.loads(f.read_text())
    for status in ("cancelled", "error", "started"):
        f.write_text(json.dumps({**d, "status": status}))
        c = _said(f)
        assert c["unknown"] and c["worst_case"] is None and "did not finish" in c["warnings"][0]


def test_vla_harness_unfinished_work(tmp_path):
    (tmp_path / "q").mkdir()
    c = _said(_sample(tmp_path / "q", queue_done=False))
    assert c["missing"] == 1 and "1 never finished" in c["warnings"][0]
    c = _said(_aggregate(tmp_path, partial=True))
    assert c["unknown"] and "did not finish" in c["warnings"][0]


def test_lerobot_tasks_far_behind_the_others(tmp_path):
    c = _said(_lerobot(tmp_path / "a", [20] * 8 + [3, 12]))
    (w,) = c["warnings"]
    assert "2 of 10 tasks" in w and "3 of 20" in w and "12 of 20" in w
    assert c["worst_case"]["n"] == 200 and c["episodes"] == 175 and c["missing"] == 0
    assert "25" in w
    # a plan nobody agrees on is not a shortfall: no count holds for most tasks
    assert _said(_lerobot(tmp_path / "b", [20, 10]))["warnings"] == []
    assert _said(_lerobot(tmp_path / "c", [5, 10, 15, 20]))["warnings"] == []
    # one or two short of the rest is not "far fewer"
    assert _said(_lerobot(tmp_path / "d", [20] * 9 + [18]))["warnings"] == []


def test_lerobot_counts_more_episodes_than_it_lists(tmp_path):
    c = _said(_lerobot(tmp_path / "a", [10, 10], overall=25))
    assert c["missing"] == 5 and "10/20" in c["warnings"][0] and "10/25" in c["warnings"][0]


def _pair(tmp_path):
    a = _even(tmp_path / "base")
    b = _arena(tmp_path / "cand", [_rec(e, i, True if i < 4 else None) for i in range(5)
                                   for e in range(4)])  # fmt: skip
    return str(a), str(b)


@pytest.mark.parametrize("argv,where", [
    (["compare", "A", "B"], "completeness"), (["gate", "A", "B"], "completeness"),
    (["transfer", "--sim", "A", "--real", "B"], "completeness"),
])  # fmt: skip
def test_the_commands_say_it_and_keep_the_recorded_rate(tmp_path, capsys, argv, where):
    a, b = _pair(tmp_path)
    argv = [{"A": a, "B": b}.get(x, x) for x in argv]
    main(argv)
    assert "16/20 (80%" in capsys.readouterr().out
    main([*argv, "--markdown"])
    assert "16/20 (80%" in capsys.readouterr().out
    main([*argv, "--json"])
    out = capsys.readouterr().out
    got = json.loads(out)
    short = [c for c in got[where] if c["missing"]]
    assert len(got[where]) == 2 and [(c["successes"], c["episodes"]) for c in short] == [(16, 16)]
    assert any("16/20" in n for n in got["notices"])


def test_the_report_says_it(tmp_path, capsys):
    _, b = _pair(tmp_path)
    assert main(["report", b, "--json", "--out", str(tmp_path / "r.json")]) == 0
    got = json.loads((tmp_path / "r.json").read_text())
    assert got["completeness"][0]["missing"] == 4
    assert main(["report", b, "--out", str(tmp_path / "r.html")]) == 0
    assert "16/20 (80%" in (tmp_path / "r.html").read_text()
    capsys.readouterr()


def test_imported_rows_keep_it(tmp_path, capsys):
    a, b = _pair(tmp_path)
    for name, path in (("a", a), ("b", b)):
        assert main(["import", path, "--name", name, "--out", str(tmp_path / name)]) == 0
    assert "16/20 (80%" in capsys.readouterr().out
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "16/20 (80%" in out and "Setup differs" not in out


def test_missing_episodes_are_said_once(tmp_path, capsys):
    _, b = _pair(tmp_path)
    main(["import", b, "--name", "b", "--out", str(tmp_path / "b")])
    main(["compare", b, b])
    text = "".join(capsys.readouterr())
    assert "recorded no success outcome" not in text  # the reader's own note, now a repeat
    assert text.count("4 episodes have no result") == 3  # the import, and compare's two runs


def test_two_imports_into_one_run_add_up(tmp_path, capsys):
    out = str(tmp_path / "rows")
    for job in ("one", "two"):
        recs = [_rec(0, i, None if i == 1 else True, job=job) for i in range(3)]
        path = _write(tmp_path / job / "episode_results.jsonl", recs)
        more = ["--append"] if job == "two" else []
        assert main(["import", str(path), "--name", "r", "--out", out, *more]) == 0
    c = _said(tmp_path / "rows")
    assert c["missing"] == 2 and (c["worst_case"]["k"], c["worst_case"]["n"]) == (4, 6)
    capsys.readouterr()


def test_a_job_with_no_success_term_is_left_out_not_missing(tmp_path, capsys):
    folder = tmp_path / "run"
    _write(folder / "pick" / "episode_results.jsonl",
           [_rec(e, i, True, job="pick") for i in range(5) for e in range(4)])  # fmt: skip
    _write(folder / "reach" / "episode_results.jsonl",
           [_rec(e, i, None, job="reach") for i in range(5) for e in range(4)])  # fmt: skip
    eps, notes = load_rows(folder)
    c = completeness(eps)
    assert c["missing"] == 0 and c["warnings"] == [] and c["worst_case"] is None, c
    assert any("20 episodes recorded no success outcome" in n for n in notes)  # but said
    assert main(["import", str(folder), "--name", "r", "--out", str(tmp_path / "o")]) == 0
    assert "20 episodes recorded no success outcome" in capsys.readouterr().out


def test_a_scene_the_scorer_does_not_apply_to_is_not_missing(tmp_path):
    f = _log(tmp_path, "a", {"s0": [1.0, 0.0], "s1": [1.0, 1.0]})
    d = json.loads(f.read_text())
    d["samples"][1]["epochs"] = [{"efficiency": 0.4}, {"efficiency": 0.9}]  # its own rubric only
    f.write_text(json.dumps(d))
    c = _said(f)
    assert c["episodes"] == 2 and c["missing"] == 0 and c["warnings"] == [], c

"""Tester: IsaacLab-Arena writes episode_results[_rebuild<N>][_rank<M>].jsonl, one JSON record per
finished episode (job_name, env_id, episode_in_env, seed, success, episode_length, and an optional
progress.overall_score in [0, 1]). relia import and compare/gate/report/rank read them directly."""

import json

import pytest

from relia.cli import main
from relia.core import store
from relia.core.completeness import completeness
from relia.core.importer import load_rows


def _rec(env, ep, ok, score=None, job="pick_cube", seed=42, **extra):
    r = {"job_name": job, "env_id": env, "episode_in_env": ep, "seed": seed, "success": ok,
         "episode_length": 120, "language_instruction": "pick up the cube", **extra}  # fmt: skip
    if score is not None:
        r["progress"] = {"overall_score": score, "all_complete": ok}
    return r


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def _run(folder, oks, scores=None, **kw):
    scores = scores or [None] * len(oks)
    recs = [
        _rec(i % 4, i // 4, ok, s, **kw) for i, (ok, s) in enumerate(zip(oks, scores, strict=True))
    ]
    return _write(folder / "pick_cube" / "episode_results.jsonl", recs).parent.parent


def test_a_single_file_imports(tmp_path, capsys):
    f = _write(tmp_path / "episode_results.jsonl",
               [_rec(0, 0, True, 1.0), _rec(1, 0, False, 0.4), _rec(0, 1, False)])  # fmt: skip
    out = tmp_path / "rows"
    assert main(["import", str(f), "--name", "a", "--out", str(out)]) == 0, capsys.readouterr()
    rows = store.read(out / "episodes.jsonl")
    assert [(e.task, e.success, e.score) for e in rows] == [
        ("pick_cube", True, 1.0),
        ("pick_cube", False, 0.4),
        ("pick_cube", False, None),
    ]
    assert len({e.seed for e in rows}) == 3
    assert rows[0].steps == 120 and rows[0].setup["source"] == "isaaclab-arena"
    assert rows[0].setup["eval_seed"] == 42


def test_a_folder_of_ranks_and_rebuilds_keeps_every_episode_apart(tmp_path):
    for name in ("episode_results_rank0.jsonl", "episode_results_rank1.jsonl",
                 "episode_results_rebuild1.jsonl"):  # fmt: skip
        _write(tmp_path / "run" / "job" / name, [_rec(0, 0, True), _rec(1, 0, False)])
    _write(tmp_path / "run" / "report" / "episode_results.jsonl", [_rec(0, 0, True)])  # generated
    rows, _ = load_rows(tmp_path / "run")
    assert len(rows) == 6 and len({(e.task, e.seed) for e in rows}) == 6
    keys = {(e.params["rebuild_index"], e.params["rank_index"], e.params["env_id"]) for e in rows}
    assert (1, None, 0) in keys and (0, 1, 1) in keys


def test_the_task_falls_back_to_the_folder_then_ungrouped(tmp_path):
    _write(tmp_path / "a" / "stack" / "episode_results.jsonl", [_rec(0, 0, True, job="")])
    rows, _ = load_rows(tmp_path / "a")
    assert rows[0].task == "stack"
    f = _write(tmp_path / "b" / "episode_results.jsonl", [_rec(0, 0, True, job=None)])
    rows, _ = load_rows(f)
    assert rows[0].task == "(ungrouped)"


def test_compare_two_runs_directly_on_success_and_on_scores(tmp_path, capsys):
    a = _run(tmp_path / "base", [True, False] * 20, [1.0, 0.2] * 20)
    b = _run(tmp_path / "cand", [True, False] * 20, [1.0, 0.8] * 20)
    assert main(["compare", str(a), str(b), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["n_a"] == 40 and "(env, episode) slots" in got["pairing"]
    assert got["verdict"] == "no meaningful difference"  # success alone can't tell them apart
    assert main(["compare", str(a), str(b), "--metric", "score", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "score" and got["mean_b"] > got["mean_a"]
    assert got["verdict"].startswith("B is better") or "better" in got["sentence"]
    assert main(["gate", str(a), str(b)]) in (0, 1)
    capsys.readouterr()
    assert main(["report", str(a), str(b), "--markdown"]) == 0


NO_IDS = json.dumps({"job_name": "x", "success": True}) + "\n"


@pytest.mark.parametrize("body", ["", "\n\n", "{not json\n", "[1, 2]\n", NO_IDS])
def test_empty_or_malformed_results_exit_2(tmp_path, capsys, body):
    f = tmp_path / "episode_results.jsonl"
    f.write_text(body)
    assert main(["import", str(f), "--name", "a", "--out", str(tmp_path / "o")]) == 2
    assert "Not imported" in capsys.readouterr().out
    assert main(["compare", str(f), str(f)]) == 2


def test_episodes_without_a_success_outcome_are_left_out_and_said(tmp_path):
    f = _write(tmp_path / "episode_results.jsonl", [_rec(0, 0, True), _rec(1, 0, None)])
    rows, notes = load_rows(f)
    (said,) = completeness(rows)["warnings"]
    assert len(rows) == 1 and "1 recorded no outcome" in said and notes == []
    g = _write(tmp_path / "none" / "episode_results.jsonl", [_rec(0, 0, None)])
    with pytest.raises(ValueError, match="success"):
        load_rows(g)


def test_a_repeated_episode_is_refused(tmp_path):
    f = _write(tmp_path / "episode_results.jsonl", [_rec(0, 0, True), _rec(0, 0, False)])
    with pytest.raises(ValueError, match="twice"):
        load_rows(f)


def test_a_score_outside_0_1_is_dropped_and_said(tmp_path):
    f = _write(tmp_path / "episode_results.jsonl", [_rec(0, 0, True, 1.5), _rec(1, 0, True, 0.5)])
    rows, notes = load_rows(f)
    assert [e.score for e in rows] == [None, 0.5] and any("[0, 1]" in n for n in notes)


def test_relia_rows_are_not_mistaken_for_arena(tmp_path):
    out = tmp_path / "rows"
    f = _write(tmp_path / "episode_results.jsonl", [_rec(0, 0, True)])
    main(["import", str(f), "--name", "a", "--out", str(out)])
    rows, notes = load_rows(out)  # relia's own episodes.jsonl: read as rows
    assert rows[0].run == "a" and notes == []


def test_runs_with_different_arena_seeds_say_so(tmp_path, capsys):
    a = _run(tmp_path / "s1", [True, False] * 10, seed=1)
    b = _run(tmp_path / "s2", [True, False] * 10, seed=2)
    assert main(["compare", str(a), str(b), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert any("eval_seed" in json.dumps(d) for d in got["setup_differs"]), got["setup_differs"]


def test_rank_and_drift_read_arena_output_directly(tmp_path, capsys):
    a = _run(tmp_path / "p1", [True] * 30 + [False] * 10)
    b = _run(tmp_path / "p2", [True] * 20 + [False] * 20)
    c = _run(tmp_path / "p3", [True] * 10 + [False] * 30)
    assert main(["rank", str(a), str(b), str(c), "--json"]) == 0
    assert [r["policy"] for r in json.loads(capsys.readouterr().out)["rows"]] == ["p1", "p2", "p3"]
    assert main(["drift", str(c), "--baseline", str(a), "--json"]) in (0, 1)
    assert json.loads(capsys.readouterr().out)["verdict"]


def test_import_prints_the_notes_and_how_rows_pair(tmp_path, capsys):
    f = _write(tmp_path / "episode_results.jsonl",
               [_rec(0, 0, True, 1.7), _rec(1, 0, None), _rec(2, 0, False)])  # fmt: skip
    assert main(["import", str(f), "--name", "a", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "1 episode has no result (1 recorded no outcome)" in out and "[0, 1]" in out
    assert "From IsaacLab-Arena" in out and "env_id" in out


def test_report_json_hashes_the_arena_files_it_read(tmp_path, capsys):
    a = _run(tmp_path / "base", [True, False] * 10)
    b = _run(tmp_path / "cand", [True, True] * 10)
    assert main(["report", str(a), str(b), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    for item in got["inputs"]:
        assert item["sha256"] and item["hashed"] == ["pick_cube/episode_results.jsonl"], item

"""compare, gate, report and drift read evaluation outputs directly, without `relia import`.

Two lerobot-eval folders, two inspect-robots logs, two vla-evaluation-harness files or two
CSVs compare in one command. Bad, empty or ambiguous input is exit 2, never a verdict."""

import json

import pytest

from relia.cli import main
from relia.core import store
from relia.core.importer import load_rows, run_names


def _lerobot(folder, successes):
    folder.mkdir(parents=True)
    task = {"task_group": "libero_object", "task_id": 0, "n_episodes": len(successes),
            "metrics": {"successes": successes, "max_rewards": [float(s) for s in successes],
                        "sum_rewards": [float(s) for s in successes]}}  # fmt: skip
    (folder / "eval_info.json").write_text(json.dumps({"per_task": [task], "overall": {}}))
    return folder


def _inspect(path, scores):
    log = {"version": 1, "status": "success",
           "eval": {"task": "reach", "policy": "p", "policy_checkpoint": path.stem,
                    "embodiment": "cubepick", "embodiment_info": {"is_simulated": True},
                    "seed": 0, "inspect_robots_version": "1.0.0"},
           "samples": [{"scene_id": "s0", "instruction": "reach",
                        "epochs": [{"success_at_end": s} for s in scores],
                        "termination_reasons": ["success" if s else "max_steps" for s in scores],
                        "events": [[] for _ in scores]}]}  # fmt: skip
    path.write_text(json.dumps(log))
    return path


def _aggregate(path, successes):
    eps = [{"episode_id": i, "metrics": {"success": s}} for i, s in enumerate(successes)]
    path.write_text(json.dumps({"benchmark": "simpler", "eval_id": path.stem,
                                "tasks": [{"task": "carrot", "episodes": eps}]}))  # fmt: skip
    return path


def _csv(path, successes):
    path.write_text("seed,success\n" + "".join(f"{i},{int(s)}\n" for i, s in enumerate(successes)))
    return path


def _json_out(capsys):
    return json.loads(capsys.readouterr().out)


def test_compare_reads_two_lerobot_eval_folders_with_the_same_name(tmp_path, capsys):
    a = _lerobot(tmp_path / "old" / "eval", [False] * 30)
    b = _lerobot(tmp_path / "new" / "eval", [True] * 30)
    assert main(["compare", str(a), str(b), "--json"]) == 0
    out = capsys.readouterr()
    d = json.loads(out.out)  # notes go to stderr, so stdout stays one JSON document
    assert "seed 1000 + i" in out.err
    assert (d["run_a"], d["run_b"]) == ("old/eval", "new/eval")
    assert (d["k_a"], d["n_a"], d["k_b"], d["n_b"]) == (0, 30, 30, 30)
    assert d["paired"] and d["verdict"] == "B better"


def test_compare_reads_eval_info_json_itself(tmp_path, capsys):
    a = _lerobot(tmp_path / "a", [True] * 10) / "eval_info.json"
    b = _lerobot(tmp_path / "b", [True] * 10) / "eval_info.json"
    assert main(["compare", str(a), str(b), "--json"]) == 0
    assert (_json_out(capsys)["run_a"]) == "a"


def test_gate_reads_two_inspect_robots_logs(tmp_path, capsys):
    a = _inspect(tmp_path / "main_log.json", [1.0] * 40)
    b = _inspect(tmp_path / "cand_log.json", [0.0] * 40)
    assert main(["gate", str(a), str(b), "--json"]) == 1
    d = _json_out(capsys)
    assert d["verdict"] == "fail" and d["cells"][0]["n_main"] == 40


def test_report_markdown_reads_two_aggregates(tmp_path, capsys):
    a = _aggregate(tmp_path / "old_aggregate.json", [True, False] * 10)
    b = _aggregate(tmp_path / "new_aggregate.json", [True] * 20)
    assert main(["report", str(a), str(b), "--markdown"]) == 0
    out = capsys.readouterr().out
    assert "old_aggregate" in out and "new_aggregate" in out and "20" in out


def test_report_html_reads_csvs(tmp_path, capsys):
    a, b = _csv(tmp_path / "a.csv", [True] * 12), _csv(tmp_path / "b.csv", [False] * 12)
    out = tmp_path / "r.html"
    assert main(["report", str(a), str(b), "--out", str(out)]) == 0
    assert out.exists()


def test_compare_reads_two_csvs(tmp_path, capsys):
    a, b = _csv(tmp_path / "a.csv", [True] * 12), _csv(tmp_path / "b.csv", [True] * 12)
    assert main(["compare", str(a), str(b), "--json"]) == 0
    assert _json_out(capsys)["n_a"] == 12


def test_drift_reads_an_eval_folder(tmp_path, capsys):
    rows = _lerobot(tmp_path / "deployed", [True] * 20)
    assert main(["drift", str(rows), "--baseline-rate", "0.5", "--json"]) == 0
    assert _json_out(capsys)["n"] == 20


def test_relia_rows_still_read_as_before(tmp_path, capsys):
    src = _lerobot(tmp_path / "src", [True] * 5)
    assert main(["import", str(src), "--name", "x", "--policy", "p", "--env", "libero",
                 "--out", str(tmp_path / "x")]) == 0  # fmt: skip
    capsys.readouterr()
    rows, notes = load_rows(tmp_path / "x")
    assert [e.run for e in rows] == ["x"] * 5 and notes == []
    with pytest.raises(store.BadRows):  # store.read stays strict: rows files only
        store.read(src / "eval_info.json")


def test_multi_benchmark_sqlite_is_exit_2_with_a_way_out(tmp_path, capsys):
    from test_import_vla_eval import _db, _ep

    db = tmp_path / "rec.sqlite"
    con = _db(db, benchmarks=("one", "two"))
    _ep(con, "a", "t", 0, "success", True, eval_id="run-one")
    con.commit()
    con.close()
    assert main(["compare", str(db), str(db), "--json"]) == 2
    err = _json_out(capsys)["error"]
    assert "benchmark" in err and "relia import" in err


@pytest.mark.parametrize("cmd", ["compare", "gate", "report"])
def test_unrecognised_or_empty_input_is_exit_2(tmp_path, capsys, cmd):
    odd = tmp_path / "odd.json"
    odd.write_text('{"hello": 1}')
    empty = tmp_path / "empty.csv"
    empty.write_text("seed,success\n")
    good = _csv(tmp_path / "good.csv", [True] * 5)
    extra = ["--markdown"] if cmd == "report" else []
    for bad in (odd, empty, tmp_path / "missing_dir"):
        assert main([cmd, str(good), str(bad), *extra]) == 2, (cmd, bad)
        assert "relia:" in capsys.readouterr().err


def test_run_names_are_unique_and_short():
    from pathlib import Path

    assert run_names([Path("x/old/eval"), Path("y/new/eval")]) == ["old/eval", "new/eval"]
    assert run_names([Path("a/eval_info.json"), Path("b.csv")]) == ["a", "b"]
    assert run_names([Path("same.csv"), Path("same.csv")]) == ["same", "same#2"]


def test_assumed_seeds_are_not_called_shared_seeds(tmp_path, capsys):
    a = _lerobot(tmp_path / "seed1100", [True, False] * 15)
    b = _lerobot(tmp_path / "seed1080", [True] * 30)
    assert main(["compare", str(a), str(b), "--json"]) == 0
    pairing = _json_out(capsys)["pairing"]
    assert "seeds both runs share" not in pairing
    assert "episode order" in pairing and "--seed" in pairing


def test_gate_names_same_named_folders_apart(tmp_path, capsys):
    a = _lerobot(tmp_path / "old" / "eval", [True] * 20)
    b = _lerobot(tmp_path / "new" / "eval", [True] * 20)
    assert main(["gate", str(a), str(b)]) == 0
    assert "new/eval vs old/eval" in capsys.readouterr().out


def test_report_page_does_not_claim_shared_seeds_it_assumed(tmp_path):
    a = _lerobot(tmp_path / "seed1100", [True] * 10)
    b = _lerobot(tmp_path / "seed1080", [True] * 10)
    out = tmp_path / "r.html"
    assert main(["report", str(a), str(b), "--out", str(out)]) == 0
    page = out.read_text()
    assert "share seeds, so their comparisons are paired" not in page
    assert "episode order" in page

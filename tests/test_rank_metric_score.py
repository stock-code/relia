"""Tester: relia rank --metric score ranks policies by mean partial credit in [0, 1], as compare,
gate and report do; success stays the default. A policy with no score at all can't be ranked on
score, and rows without one count 1/0 by success, said on stderr."""

import json

from test_gate_metric_score import _arena, rows

from relia.cli import main


def _run(capsys, *argv):
    code = main(["rank", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_arena_policies_that_all_succeed_rank_apart_on_score(tmp_path, capsys):
    folders = [str(_arena(tmp_path / n, [m] * 64, s)) for n, m, s in
               (("low", 0.3, 1), ("mid", 0.6, 2), ("high", 0.9, 3))]  # fmt: skip
    code, out, _ = _run(capsys, *folders, "--json")
    assert code == 0
    got = json.loads(out)
    assert got["metric"] == "success"
    assert {r["mean"] for r in got["rows"]} == {1.0}  # every episode succeeded: no order
    code, out, _ = _run(capsys, *folders, "--metric", "score", "--json")
    assert code == 0
    got = json.loads(out)
    assert got["metric"] == "score"
    assert [r["policy"] for r in got["rows"]] == ["high", "mid", "low"]
    assert got["clearly_ahead"] == 2
    assert abs(got["rows"][0]["mean"] - 0.9) < 0.05
    code, out, _ = _run(capsys, *folders, "--metric", "score")
    assert code == 0 and "mean score" in out


def test_rows_without_a_score_fall_back_to_success_and_say_so(tmp_path, capsys):
    a = rows(tmp_path, "a", [0.2, 0.3, 0.4, 0.5])
    b = rows(tmp_path, "b", [0.6, 0.7, 0.8, None], success=[True, True, True, False])
    c = rows(tmp_path, "c", [0.9, 0.9, 0.9, 0.9])
    code, out, err = _run(capsys, str(a), str(b), str(c), "--metric", "score", "--json")
    assert code == 0
    got = json.loads(out)
    assert got["metric"] == "score"
    mean_b = next(r["mean"] for r in got["rows"] if r["policy"] == "b")
    assert abs(mean_b - (0.6 + 0.7 + 0.8 + 0.0) / 4) < 1e-9
    assert "1 of b's rows record no score: they count as 1 for a success and 0 for a failure" in err


def test_a_policy_with_no_score_at_all_is_exit_2(tmp_path, capsys):
    a = rows(tmp_path, "a", [0.2, 0.3])
    b = rows(tmp_path, "b", [None, None], success=[True, False])
    c = rows(tmp_path, "c", [0.9, 0.8])
    code, out, err = _run(capsys, str(a), str(b), str(c), "--metric", "score")
    assert code == 2 and "b" in err and "--metric success" in err
    code, out, _ = _run(capsys, str(a), str(b), str(c), "--metric", "score", "--json")
    assert code == 2 and "--metric success" in json.loads(out)["error"]


def test_metric_score_with_a_scores_csv_is_refused(tmp_path, capsys):
    f = tmp_path / "t.csv"
    f.write_text("policy,score\na,1\nb,0\nc,1\n")
    code, _, err = _run(capsys, str(f), "--policy-col", "policy", "--score-col", "score",
                        "--metric", "score")  # fmt: skip
    assert code == 2 and "--score-col" in err

"""Tester: relia report --metric score shows mean partial credit in [0, 1] with a 95% Student-t
interval (HTML, --markdown, --json) and compares runs on it, so a report agrees with
`relia gate --metric score`. A run that records no score at all can't be reported on score."""

import json

from test_gate_metric_score import rows, scores

from relia.cli import main


def two(tmp_path, n=60):
    ok = [True] * n  # both always succeed: only the score tells them apart
    a = rows(tmp_path, "main", scores(1, n, 0.85), ok)
    b = rows(tmp_path, "pr", scores(2, n, 0.55), ok)
    return a, b


def test_markdown_shows_mean_scores_and_a_score_verdict(tmp_path, capsys):
    a, b = two(tmp_path)
    assert main(["report", str(a), str(b), "--markdown"]) == 0
    plain = capsys.readouterr().out
    assert "| Success (baseline) |" in plain and "Mean score" not in plain  # default unchanged
    assert main(["report", str(a), str(b), "--markdown", "--metric", "score"]) == 0
    card = capsys.readouterr().out
    assert "| Mean score (baseline) |" in card and "Success (baseline)" not in card
    row = next(line for line in card.splitlines() if line.startswith("| pr |"))
    assert "0.5" in row and "n=60" in row  # mean ~0.55 with its sample size
    assert "main is better than pr by" in card and "points of mean score" in card


def test_json_records_the_metric_mean_scores_and_score_verdicts(tmp_path, capsys):
    a, b = two(tmp_path)
    assert main(["report", str(a), str(b), "--json"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert plain["metric"] == "success" and "baseline_score" not in plain["runs"][0]
    assert main(["report", str(a), str(b), "--json", "--metric", "score"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "score"
    run = {r["run"]: r for r in got["runs"]}
    s = run["pr"]["baseline_score"]
    assert s["n"] == 60 and s["no_score"] == 0 and 0.45 < s["mean"] < 0.65
    lo, hi = s["ci_95"]
    assert lo < s["mean"] < hi and 0 <= lo and hi <= 1
    cell = got["comparisons"][0]["cells"][0]
    assert cell["k_a"] == cell["k_b"] == 60  # success can't tell them apart
    sc = cell["score"]
    assert sc["verdict"] == "A better" and sc["paired"] and sc["diff"] < 0
    assert sc["diff_ci"][1] < 0 and "points of mean score" in sc["sentence"]


def test_html_shows_the_mean_score_and_the_score_verdict(tmp_path, capsys):
    a, b = two(tmp_path)
    out = tmp_path / "r.html"
    assert main(["report", str(a), str(b), "--out", str(out), "--metric", "score"]) == 0
    page = out.read_text()
    assert "Mean score" in page and "points of mean score" in page
    assert "curves and tables below show success rates" in page


def test_isaaclab_arena_output_reports_scores_where_success_is_tied(tmp_path, capsys):
    from test_action_gate import _arena

    a, b = _arena(tmp_path / "base", 0.85, 1), _arena(tmp_path / "cand", 0.6, 2)
    assert main(["report", str(a), str(b), "--markdown", "--metric", "score"]) == 0
    card = capsys.readouterr().out
    assert "| Mean score (baseline) |" in card and "points of mean score" in card


def test_a_run_with_no_scores_is_an_error_and_a_partial_one_a_note(tmp_path, capsys):
    a = rows(tmp_path, "main", scores(1, 30, 0.8))
    none = rows(tmp_path, "none", [None] * 30, [True] * 30)
    assert main(["report", str(a), str(none), "--markdown", "--metric", "score"]) == 2
    err = capsys.readouterr().err
    assert "--metric score needs rows that record a score" in err and "none's 30 rows" in err
    assert main(["report", str(none), "--json", "--metric", "score"]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    half = rows(tmp_path, "half", [None] * 10 + scores(1, 20, 0.8), [True] * 30)
    assert main(["report", str(half), "--markdown", "--metric", "score"]) == 0
    out = capsys.readouterr()
    assert "10 of half's rows record no score" in out.err
    assert "10 of half's rows record no score" in out.out  # the card says it too

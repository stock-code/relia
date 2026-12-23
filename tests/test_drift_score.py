"""Tester: relia drift --metric score watches mean partial credit in [0, 1] after deployment.
An IsaacLab-Arena stream where every episode succeeds but progress falls is caught; success alone
can't see it. Same guarantees as on success: checked after every episode, alarms on no drop at
most alpha of the time, exit 1 only for an alarm, bad input exit 2."""

import dataclasses
import json
import random

import pytest
from test_report import ep

from relia.cli import main
from relia.core import store
from relia.core.drift import baseline_from_scores, monitor_scores


def scores(mean, n, seed, sd=0.1):
    rng = random.Random(seed)
    return [min(1.0, max(0.0, rng.gauss(mean, sd))) for _ in range(n)]


def test_no_drop_alarms_at_most_alpha_of_the_time_however_often_checked():
    # Beta(8, 2) has mean exactly 0.8 (a clipped normal's mean sits below its centre)
    rngs = [random.Random(s) for s in range(400)]
    runs = [[rng.betavariate(8, 2) for _ in range(400)] for rng in rngs]
    alarms = sum(monitor_scores(r, 0.8).alarm_at is not None for r in runs)
    assert alarms <= 20  # alpha = 0.05 of 400 streams


def test_binary_scores_at_the_baseline_also_stay_quiet():
    rng = random.Random(3)
    runs = [[float(rng.random() < 0.7) for _ in range(300)] for _ in range(300)]
    assert sum(monitor_scores(r, 0.7).alarm_at is not None for r in runs) <= 15


def test_a_higher_mean_never_looks_like_a_drop():
    assert all(monitor_scores(scores(0.9, 300, s), 0.8).alarm_at is None for s in range(100))


def test_a_drop_of_ten_points_is_caught_and_said_with_its_interval():
    d = monitor_scores(scores(0.7, 400, 1), 0.8)
    assert d.alarm_at is not None and d.alarm_at < 100
    assert "mean score" in d.sentence and "95% interval" in d.sentence and "0.80" in d.sentence


def test_bad_baselines_and_out_of_range_scores_are_refused():
    for b in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            monitor_scores([0.5], b)
    with pytest.raises(ValueError):
        monitor_scores([1.2], 0.5)


def test_baseline_from_scores_is_the_lower_end_and_refuses_no_spread_below_30():
    lo = baseline_from_scores(scores(0.8, 200, 2))
    assert 0.75 < lo < 0.8
    with pytest.raises(ValueError, match="30"):
        baseline_from_scores([0.8] * 10)  # every score the same: 10 episodes don't prove it
    assert baseline_from_scores([0.8] * 40) == pytest.approx(0.8)


def arena(folder, means, seed=0):
    """IsaacLab-Arena episode_results.jsonl, all successes, progress at each mean in turn."""
    rng = random.Random(seed)
    recs = [
        {"job_name": "pick", "env_id": i % 8, "episode_in_env": i // 8, "seed": 7,
         "success": True, "episode_length": 50,
         "progress": {"overall_score": min(1.0, max(0.0, rng.gauss(m, 0.08)))}}
        for i, m in enumerate(means)
    ]  # fmt: skip
    f = folder / "pick" / "episode_results.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(folder)


def test_isaaclab_arena_progress_drift_is_caught_where_success_sees_nothing(tmp_path, capsys):
    base = arena(tmp_path / "base", [0.85] * 120, 1)
    now = arena(tmp_path / "now", [0.85] * 40 + [0.6] * 120, 2)
    assert main(["drift", now, "--baseline", base]) == 0  # every episode succeeded
    capsys.readouterr()
    assert main(["drift", now, "--baseline", base, "--metric", "score"]) == 1
    out = capsys.readouterr().out
    assert "Dropped" in out and "mean score" in out and "baseline: mean score" in out
    assert main(["drift", now, "--baseline", base, "--metric", "score", "--json"]) == 1
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "score" and got["verdict"] == "alarm" and got["alarm_at"] > 40
    assert 0.6 < got["mean_score"] < 0.85 and got["ci"][0] < got["mean_score"] < got["ci"][1]
    assert 0.8 < got["baseline"] < 0.85


def test_json_says_the_metric_on_success_too(tmp_path, capsys):
    store.append(tmp_path / "now" / "episodes.jsonl", [ep("p", i) for i in range(50)])
    assert main(["drift", str(tmp_path / "now"), "--baseline-rate", "0.8", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "success" and "mean_score" not in got


def _scored(path, vals):
    rows = [dataclasses.replace(ep("p", i, ok=v is None or v >= 0.5), score=v)
            for i, v in enumerate(vals)]  # fmt: skip
    store.append(path / "episodes.jsonl", rows)
    return str(path)


def test_rows_without_a_score_count_as_success_and_are_counted(tmp_path, capsys):
    now = _scored(tmp_path / "now", [0.9] * 30 + [None] * 10)
    assert main(["drift", now, "--baseline-rate", "0.5", "--metric", "score"]) == 0
    captured = capsys.readouterr()
    assert "10 of p's rows record no score" in captured.err
    assert "mean score" in captured.out


def test_a_run_with_no_scores_is_exit_2_pointing_to_success(tmp_path, capsys):
    now = _scored(tmp_path / "now", [None] * 20)
    base = _scored(tmp_path / "base", [0.8, 0.7] * 30)
    for argv in (["drift", now, "--baseline-rate", "0.5"], ["drift", base, "--baseline", now]):
        assert main([*argv, "--metric", "score"]) == 2, argv
        assert "--metric success" in capsys.readouterr().err
        assert main([*argv, "--metric", "score", "--json"]) == 2
        got = json.loads(capsys.readouterr().out)
        assert got["verdict"] == "error" and "--metric success" in got["error"]


def test_a_no_spread_baseline_below_30_episodes_is_exit_2(tmp_path, capsys):
    base = _scored(tmp_path / "base", [0.8] * 12)
    now = _scored(tmp_path / "now", [0.3] * 12)
    assert main(["drift", now, "--baseline", base, "--metric", "score"]) == 2
    err = capsys.readouterr().err
    assert "30" in err and "--baseline-rate" in err


def test_baseline_rate_is_a_mean_score_to_hold_under_score(tmp_path, capsys):
    now = _scored(tmp_path / "now", [0.5, 0.6, 0.4, 0.55] * 30)
    assert main(["drift", now, "--baseline-rate", "0.8", "--metric", "score"]) == 1
    assert "below the baseline 0.80" in capsys.readouterr().out


def test_successes_and_rate_still_count_successes_under_score(tmp_path, capsys):
    now = arena(tmp_path / "now", [0.85] * 60, 3)  # every episode succeeds, none scores 1
    assert main(["drift", now, "--baseline-rate", "0.5", "--metric", "score", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["successes"] == 60 and got["rate"] == 1.0 and got["n"] == 60

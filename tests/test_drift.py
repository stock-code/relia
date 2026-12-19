"""Tester: the drift monitor alarms on a real drop, quickly, and almost never on no drop."""

import random

import pytest

from relia.core.drift import baseline_from, monitor


def stream(p, n, seed):
    rng = random.Random(seed)
    return [rng.random() < p for _ in range(n)]


def test_no_drop_alarms_at_most_alpha_of_the_time_however_often_checked():
    alarms = sum(monitor(stream(0.8, 400, s), 0.8).alarm_at is not None for s in range(400))
    assert alarms <= 20  # alpha = 0.05 of 400 streams


def test_a_better_policy_never_looks_like_a_drop():
    assert all(monitor(stream(0.95, 300, s), 0.8).alarm_at is None for s in range(100))


def test_a_20_point_drop_is_caught_quickly():
    stops = [monitor(stream(0.6, 400, s), 0.8).alarm_at for s in range(200)]
    caught = sorted(s for s in stops if s is not None)
    assert len(caught) >= 0.95 * 200
    assert caught[len(caught) // 2] <= 80  # median episodes to the alarm


def test_the_alarm_says_what_it_saw():
    d = monitor([True] * 5 + [False] * 30, 0.8)
    assert d.alarm_at is not None and d.alarm_at < 35
    assert d.sentence.startswith("Dropped: after") and "below the baseline 80%" in d.sentence
    quiet = monitor([True] * 10, 0.8)
    assert quiet.alarm_at is None and quiet.sentence.startswith("No drop detected")


def test_a_baseline_from_an_earlier_run_is_its_lower_bound():
    assert baseline_from(160, 200) == pytest.approx(0.739, abs=0.002)
    with pytest.raises(ValueError):
        monitor([True], 1.0)


def test_drift_command_exits_1_on_a_drop_and_0_otherwise(tmp_path, capsys):
    from test_report import ep

    from relia.cli import main
    from relia.core import store

    good = [ep("p", i, ok=i % 10 != 0) for i in range(200)]  # 90%
    bad = [ep("p", i, ok=i % 2 == 0) for i in range(200)]  # 50%
    store.append(tmp_path / "base" / "episodes.jsonl", good)
    store.append(tmp_path / "now" / "episodes.jsonl", bad)
    assert main(["drift", str(tmp_path / "now"), "--baseline", str(tmp_path / "base")]) == 1
    assert "Dropped" in capsys.readouterr().out
    assert main(["drift", str(tmp_path / "base"), "--baseline-rate", "0.8"]) == 0
    assert main(["drift", str(tmp_path / "now")]) == 2  # no baseline: bad input, not an alarm

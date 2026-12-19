"""relia drift: exit 1 is only ever an alarm; bad input is exit 2, with --json as in compare."""

import json

import pytest
from test_report import ep

from relia.cli import main
from relia.core import store


@pytest.fixture
def runs(tmp_path):
    store.append(
        tmp_path / "base" / "episodes.jsonl", [ep("p", i, ok=i % 10 != 0) for i in range(200)]
    )
    store.append(
        tmp_path / "now" / "episodes.jsonl", [ep("p", i, ok=i % 2 == 0) for i in range(200)]
    )
    store.append(tmp_path / "zero" / "episodes.jsonl", [ep("p", i, ok=False) for i in range(20)])
    (tmp_path / "bad.jsonl").write_text("{not json\n")
    return tmp_path


def bad_inputs(t):
    now = str(t / "now")
    return [
        ["drift", now],  # neither baseline
        ["drift", now, "--baseline-rate", "0.8", "--baseline", str(t / "base")],  # both
        ["drift", str(t / "missing"), "--baseline-rate", "0.8"],
        ["drift", str(t / "bad.jsonl"), "--baseline-rate", "0.8"],
        ["drift", now, "--baseline", str(t / "missing")],
        ["drift", now, "--baseline-rate", "0"],
        ["drift", now, "--baseline-rate", "1"],
        ["drift", now, "--baseline-rate", "1.2"],
        ["drift", now, "--baseline-rate", "0.8", "--alpha", "0"],
        ["drift", now, "--baseline-rate", "0.8", "--alpha", "1"],
        ["drift", now, "--baseline", str(t / "zero")],  # its 95% lower bound is 0
    ]


def test_bad_input_is_exit_2_never_1(runs, capsys):
    for argv in bad_inputs(runs):
        assert main(argv) == 2, argv
        err = capsys.readouterr().err
        assert err.startswith("relia: "), (argv, err)


def test_bad_input_with_json_is_a_json_error(runs, capsys):
    for argv in bad_inputs(runs):
        assert main([*argv, "--json"]) == 2, argv
        out = json.loads(capsys.readouterr().out)
        assert out["verdict"] == "error" and out["exit_code"] == 2 and out["error"], argv


def test_an_unreadable_baseline_is_named_as_the_baseline(runs, capsys):
    assert main(["drift", str(runs / "now"), "--baseline", str(runs / "missing")]) == 2
    assert capsys.readouterr().err.startswith("relia: can't read --baseline ")


def test_json_verdicts_match_the_text(runs, capsys):
    assert main(["drift", str(runs / "now"), "--baseline", str(runs / "base"), "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "alarm" and d["exit_code"] == 1 and isinstance(d["alarm_at"], int)
    assert d["sentence"].startswith("Dropped") and d["threshold"] == pytest.approx(20)
    k, n = d["successes"], d["n"]
    assert n == d["alarm_at"] and d["rate"] == pytest.approx(k / n)
    lo, hi = d["ci"]
    assert lo < d["rate"] < hi and d["notices"] == []
    assert main(["drift", str(runs / "base"), "--baseline-rate", "0.8", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "ok" and d["alarm_at"] is None and d["n"] == 200


def test_demo_rows_carry_their_notice(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    rows = str(tmp_path / "current")
    assert main(["drift", rows, "--baseline-rate", "0.5"]) in (0, 1)
    text = capsys.readouterr().out
    assert main(["drift", rows, "--baseline-rate", "0.5", "--json"]) in (0, 1)
    notes = json.loads(capsys.readouterr().out)["notices"]
    assert notes and notes[0] in text

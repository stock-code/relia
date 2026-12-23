"""Tester: gate --markdown and drift --markdown print a paste-ready card (for a merge request in
any CI, an issue or a deployment log) drawn from the --json report, with the same exit codes;
--json alongside it is refused, and bad input stays a plain `relia: ...` line on stderr with
nothing on stdout."""

import json

import pytest
from test_gate_metric_score import rows, scores
from test_report import ep, make_run

from relia.cli import main
from relia.core import store


def _run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def _both(capsys, *argv):
    """(card, json report, exit code) for the same arguments, each exit code checked equal."""
    c1, card, _ = _run(capsys, *argv, "--markdown")
    c2, out, _ = _run(capsys, *argv, "--json")
    assert c1 == c2
    return card, json.loads(out), c1


@pytest.mark.parametrize("cmd", [["gate", "a", "b"], ["drift", "a", "--baseline-rate", "0.8"]])
def test_json_and_markdown_together_exit_2(capsys, cmd):
    code, out, err = _run(capsys, *cmd, "--json", "--markdown")
    assert code == 2 and out == "" and "pick one" in err


def test_gate_pass_card(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "main", 0.8, [("brightness", 1.0, 0.6)])
    fb, _ = make_run(tmp_path, "cand", 0.8, [("brightness", 1.0, 0.6)])
    card, d, code = _both(capsys, "gate", str(fa), str(fb))
    assert code == 0 and d["verdict"] == "pass"
    assert card.startswith("### relia gate: PASS\n")
    assert "| Current | main |" in card and "| Candidate | cand |" in card
    assert (
        "| Metric | success |" in card and "| Family-wise confidence | 95% (alpha 0.05) |" in card
    )
    assert "| Cell | Current | Candidate | Change (family-wise CI) | Verdict |" in card
    for c in d["cells"]:
        lo, hi = c["diff_ci"]
        assert f"| {c['cell']} | {c['k_main']}/{c['n_main']} (" in card
        assert f"{100 * lo:+.0f} to {100 * hi:+.0f} points" in card
    assert "hold for all 2 cells at once" in card


def test_gate_regression_card_exits_1(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "main", 0.9, [])
    fb, _ = make_run(tmp_path, "cand", 0.5, [], seed=1)
    card, d, code = _both(capsys, "gate", str(fa), str(fb))
    assert code == 1 and d["verdict"] == "fail"
    assert card.startswith("### relia gate: REGRESSION\n")
    assert "| baseline |" in card and "| REGRESSION |" in card


def test_gate_unsettled_cell_says_how_many_more(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "main", 0.7, [], n=30)
    fb, _ = make_run(tmp_path, "cand", 0.6, [], n=30, seed=3)
    card, d, code = _both(capsys, "gate", str(fa), str(fb))
    c = d["cells"][0]
    assert code == 0 and c["verdict"] == "unsettled" and c["episodes_needed"]
    assert f"unsettled: about {c['episodes_needed']} episodes each would settle it" in card


def test_gate_score_card(tmp_path, capsys):
    fa = rows(tmp_path, "main", scores(1, 40, 0.8))
    fb = rows(tmp_path, "cand", scores(2, 40, 0.4))
    card, d, code = _both(capsys, "gate", str(fa), str(fb), "--metric", "score")
    assert code == 1
    c = d["cells"][0]
    assert "| Metric | mean score |" in card
    assert (
        f"| baseline | mean {c['mean_main']:.3f} (n=40) | mean {c['mean_candidate']:.3f} (n=40) |"
        in card
    )


def test_gate_no_spread_reason_kept(tmp_path, capsys):
    fa = rows(tmp_path, "main", [0.5] * 5)
    fb = rows(tmp_path, "cand", [0.5] * 5)
    card, d, code = _both(capsys, "gate", str(fa), str(fb), "--metric", "score")
    assert d["cells"][0]["verdict"] == "unsettled" and code == 0
    assert "no spread" in card


def test_gate_missing_scores_noted(tmp_path, capsys):
    fa = rows(tmp_path, "main", scores(1, 40, 0.8))
    eps = [ep("cand", 1000 + i, ok=i % 3 != 0) for i in range(40)]
    eps[0].score = 0.7
    store.append(tmp_path / "cand" / "episodes.jsonl", eps)
    card, _, _ = _both(capsys, "gate", str(fa), str(tmp_path / "cand"), "--metric", "score")
    assert "39 of cand's rows record no score" in card


def test_gate_pipe_in_a_run_name_is_escaped(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "a|b", 0.8, [])
    fb, _ = make_run(tmp_path, "cand", 0.8, [])
    card, _, _ = _both(capsys, "gate", str(fa), str(fb))
    assert "| Current | a\\|b |" in card


def test_gate_bad_input_plain_stderr(tmp_path, capsys):
    code, out, err = _run(
        capsys, "gate", str(tmp_path / "nope"), str(tmp_path / "no"), "--markdown"
    )
    assert code == 2 and out == "" and err.startswith("relia: no rows at")


@pytest.fixture
def deployed(tmp_path):
    store.append(
        tmp_path / "base" / "episodes.jsonl", [ep("p", i, ok=i % 10 != 0) for i in range(200)]
    )
    store.append(
        tmp_path / "now" / "episodes.jsonl", [ep("p", i, ok=i % 2 == 0) for i in range(200)]
    )
    store.append(
        tmp_path / "fine" / "episodes.jsonl", [ep("p", i, ok=i % 10 != 0) for i in range(200)]
    )
    return tmp_path


def test_drift_alarm_card_exits_1(deployed, capsys):
    card, d, code = _both(capsys, "drift", str(deployed / "now"), "--baseline-rate", "0.85")
    assert code == 1 and d["verdict"] == "alarm"
    assert card.startswith("### relia drift: DRIFT\n")
    lo, hi = d["ci"]
    assert (
        f"| Success rate | {d['successes']}/{d['n']} ({100 * lo:.0f}-{100 * hi:.0f}%, 95%) |"
        in card
    )
    assert "| Baseline | 85% |" in card and f"| Alarm at | episode {d['alarm_at']} |" in card
    assert f"| Evidence (e-value) | {d['e_value']:.3g} (alarm at 20) |" in card
    assert d["sentence"] in card


def test_drift_ok_card(deployed, capsys):
    card, d, code = _both(
        capsys, "drift", str(deployed / "fine"), "--baseline", str(deployed / "base")
    )
    assert code == 0 and d["verdict"] == "ok"
    assert card.startswith("### relia drift: OK\n") and "| Alarm at | no alarm |" in card
    assert f"| Episodes watched | {d['n']} |" in card


def test_drift_score_card(tmp_path, capsys):
    f = rows(tmp_path, "now", scores(4, 80, 0.4))
    card, d, code = _both(capsys, "drift", str(f), "--baseline-rate", "0.8", "--metric", "score")
    assert (
        code == 1
        and "| Metric | mean score |" in card
        and "| Baseline | mean score 0.800 |" in card
    )
    lo, hi = d["ci"]
    assert f"| Mean score | {d['mean_score']:.3f} ({lo:.3f} to {hi:.3f}, 95%) |" in card


def test_drift_missing_scores_noted(tmp_path, capsys):
    eps = [ep("now", 1000 + i, ok=i % 2 == 0) for i in range(40)]
    for e in eps[:30]:
        e.score = 0.3
    store.append(tmp_path / "now" / "episodes.jsonl", eps)
    card, d, _ = _both(
        capsys, "drift", str(tmp_path / "now"), "--baseline-rate", "0.8", "--metric", "score"
    )
    assert d["score_notes"] == ["10 of now's rows record no score: they count as 1 for a "
                                "success and 0 for a failure"]  # fmt: skip
    assert d["score_notes"][0] in card


def test_drift_bad_input_plain_stderr(deployed, capsys):
    code, out, err = _run(
        capsys, "drift", str(deployed / "now"), "--baseline-rate", "1.2", "--markdown"
    )
    assert code == 2 and out == "" and err.startswith("relia: --baseline-rate")

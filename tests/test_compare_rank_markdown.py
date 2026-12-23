"""Tester: compare --markdown and rank --markdown print a paste-ready card (for a PR, an issue or
a model card) drawn from the --json report, with the same exit codes; --json alongside it is
refused, and bad input stays a plain `relia: ...` line on stderr with nothing on stdout."""

import json

import pytest
from test_compare_json import _suite
from test_gate_metric_score import _arena, rows
from test_report import make_run

from relia.cli import main


def _run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def _both(capsys, *argv):
    """(card, json report) for the same arguments, each with its exit code checked equal."""
    c1, card, _ = _run(capsys, *argv, "--markdown")
    c2, out, _ = _run(capsys, *argv, "--json")
    assert c1 == c2
    return card, json.loads(out)


@pytest.mark.parametrize("cmd", [["compare", "a", "b"], ["rank", "a", "b", "c"]])
def test_json_and_markdown_together_exit_2(capsys, cmd):
    code, out, err = _run(capsys, *cmd, "--json", "--markdown")
    assert code == 2 and out == "" and "pick one" in err


def test_compare_baseline_success_card(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    card, d = _both(capsys, "compare", str(fa), str(fb))
    assert card.startswith("### relia compare: act_replan50 better\n")
    assert f"| act | {d['k_a']}/{d['n_a']} (" in card and f"| act_replan50 | {d['k_b']}/" in card
    assert "| Change (act_replan50 − act) | +" in card and " points (+" in card
    assert "| Paired | yes |" in card and "| Cell | baseline |" in card
    assert d["sentence"] in card and d["pairing"] in card


def test_compare_unsettled_says_how_many_more(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "a", 0.6, [], n=30)
    fb, _ = make_run(tmp_path, "b", 0.65, [], n=30, seed=1)
    card, d = _both(capsys, "compare", str(fa), str(fb))
    assert d["verdict"] == "can't tell yet" and d["episodes_needed"]
    assert f"| More episodes to settle | about {d['episodes_needed']} each |" in card


def test_compare_score_card(tmp_path, capsys):
    fa = rows(tmp_path, "low", [0.2, 0.3, 0.4, 0.3] * 10)
    fb = rows(tmp_path, "high", [0.8, 0.9, 0.7, 0.8] * 10)
    card, d = _both(capsys, "compare", str(fa), str(fb), "--metric", "score")
    assert card.startswith("### relia compare: high better\n")
    assert "| Metric | mean score |" in card
    assert f"| low | mean {d['mean_a']:.3f} (n=40) |" in card
    assert f"| Change (high − low) | {d['diff']:+.3f} (" in card


def test_compare_score_card_says_which_rows_fell_back(tmp_path, capsys):
    fa = rows(tmp_path, "a", [0.2, 0.3, None, 0.3] * 5, success=[False, False, True, False] * 5)
    fb = rows(tmp_path, "b", [0.8, 0.9, 0.7, 0.8] * 5)
    card, _ = _both(capsys, "compare", str(fa), str(fb), "--metric", "score")
    assert "5 of a's rows record no score: they count as 1 for a success" in card


def test_compare_by_task_card(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": 0.5, "t2": 0.9, "pick|place": 0.7}, 1)
    fb, _ = _suite(tmp_path, "b", {"t1": 0.95, "t2": 0.9, "pick|place": 0.2}, 2)
    card, d = _both(capsys, "compare", str(fa), str(fb), "--by-task")
    assert card.startswith("### relia compare: b vs a by task\n")
    assert "| Task | a | b | Change (95% CI) | Verdict |" in card
    body = [line for line in card.splitlines() if line.startswith("| ") and "/" in line]
    assert len(body) == len(d["tasks"]) == 3
    assert r"| pick\|place |" in card  # a pipe in a name can't break the table
    assert "| t1 | " in card and "| b better |" in card and "| a better |" in card
    assert "all 3 tasks at once (Bonferroni)" in card


def test_compare_sequential_card(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    card, d = _both(capsys, "compare", str(fa), str(fb), "--sequential")
    assert card.startswith("### relia compare: act_replan50 better (sequential, anytime-valid)")
    assert "| Pairs | 200 of 200 |" in card and f"| Stopped at | {d['stopped_at']} |" in card
    assert "| E-value |" in card and d["sentence"] in card


def test_compare_bad_input_is_plain_stderr(tmp_path, capsys):
    code, out, err = _run(capsys, "compare", str(tmp_path / "nope"), str(tmp_path / "x"),
                          "--markdown")  # fmt: skip
    assert code == 2 and out == "" and err.startswith("relia: ")
    fa, _ = _suite(tmp_path, "a", {"t1": 0.5}, 1)
    fb, _ = _suite(tmp_path, "b", {"t2": 0.5}, 2)
    code, out, err = _run(capsys, "compare", str(fa), str(fb), "--by-task", "--markdown")
    assert code == 2 and out == "" and "share no task" in err


def test_rank_success_card(tmp_path, capsys):
    fs = [make_run(tmp_path, n, p, [], seed=s)[0] for n, p, s in
          (("weak", 0.3, 1), ("mid", 0.6, 2), ("strong", 0.95, 3))]  # fmt: skip
    card, d = _both(capsys, "rank", *map(str, fs))
    assert card.startswith("### relia rank: 3 policies on success\n")
    assert "| Rank | Policy | Success rate (95% CI) | n | Rank range | Gap to next |" in card
    for r in d["rows"]:
        assert f"| {r['rank']} | {r['policy']} | {r['mean']:.2f} (" in card
    assert f"Clearly ahead of the next one: {d['clearly_ahead']} of 2" in card
    assert "Resampled by shared slots (paired)." in card


def test_rank_score_card(tmp_path, capsys):
    folders = [str(_arena(tmp_path / n, [m] * 64, s)) for n, m, s in
               (("low", 0.3, 1), ("mid", 0.6, 2), ("high", 0.9, 3))]  # fmt: skip
    card, _ = _both(capsys, "rank", *folders, "--metric", "score")
    assert card.startswith("### relia rank: 3 policies on mean score\n")
    assert "| Mean score (95% CI) |" in card
    assert [
        ln.split(" | ")[1] for ln in card.splitlines() if ln[:4] in ("| 1 ", "| 2 ", "| 3 ")
    ] == ["high", "mid", "low"]
    assert "partial credit" in card


def test_rank_score_card_keeps_the_fallback_note(tmp_path, capsys):
    a = rows(tmp_path, "a", [0.2, 0.3, 0.4, 0.5])
    b = rows(tmp_path, "b", [0.6, 0.7, 0.8, None], success=[True, True, True, False])
    c = rows(tmp_path, "c", [0.9, 0.9, 0.9, 0.9])
    card, d = _both(capsys, "rank", str(a), str(b), str(c), "--metric", "score")
    assert d["score_notes"] == ["1 of b's rows record no score: they count as 1 for a success "
                                "and 0 for a failure"]  # fmt: skip
    assert "1 of b's rows record no score" in card


def test_rank_csv_card_escapes_names(tmp_path, capsys):
    p = tmp_path / "runs.csv"
    lines = ["model,score,task"]
    for m, rate in (("pi|0", 0.9), ("act", 0.5), ("diffusion", 0.2)):
        lines += [f"{m},{int(i < rate * 40)},t" for i in range(40)]
    p.write_text("\n".join(lines) + "\n")
    card, _ = _both(capsys, "rank", str(p), "--policy-col", "model", "--score-col", "score",
                    "--group-col", "task")  # fmt: skip
    assert r"| 1 | pi\|0 | 0.90 (" in card
    assert "Trials resampled per policy within each task" in card


def test_rank_bad_input_is_plain_stderr(tmp_path, capsys):
    a = rows(tmp_path, "a", [0.2, 0.3])
    code, out, err = _run(capsys, "rank", str(a), "--markdown")
    assert code == 2 and out == "" and err == "relia: rank needs 2 or more policies\n"

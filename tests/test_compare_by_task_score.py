"""Tester: compare --by-task --metric score shows which tasks gained or lost partial credit, with
Student-t intervals that hold for every task at once (Bonferroni); text, --json and --markdown."""

import json
import random
from dataclasses import replace

import pytest
from test_compare_rank_markdown import _both, _run
from test_gate_metric_score import _write
from test_report import ep

from relia.cli import main
from relia.core import store
from relia.core.report import per_task_scores
from relia.core.stats import compare_scores, score_diff, t_ppf

SCORE = ("--by-task", "--metric", "score")


def _suite(tmp_path, name, tasks, params=None):
    """{task: [score or None, ...]}; every row a failure, so success can't tell the runs apart."""
    eps = [
        replace(ep(name, 1000 + i, ok=False, task=t), score=s, params=params(i) if params else {})
        for t, vals in tasks.items()
        for i, s in enumerate(vals)
    ]
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f, eps


def _noisy(seed, n, mean):
    rng = random.Random(seed)
    return [min(1.0, max(0.0, rng.gauss(mean, 0.1))) for _ in range(n)]


def _arena(folder, means, seed, n=48):
    """An IsaacLab-Arena suite: one job per task, success the same everywhere."""
    rng = random.Random(seed)
    for job, m in means.items():
        recs = [
            {"job_name": job, "env_id": i % 8, "episode_in_env": i // 8, "seed": 7,
             "success": True, "episode_length": 50,
             "progress": {"overall_score": min(1.0, max(0.0, rng.gauss(m, 0.1)))}}
            for i in range(n)
        ]  # fmt: skip
        _write(folder / job / "episode_results.jsonl", recs)
    return folder


def test_arena_tasks_diverge_on_score_where_success_is_tied(tmp_path, capsys):
    a = _arena(tmp_path / "base", {"open": 0.5, "pick": 0.5, "pour": 0.8}, 1)
    b = _arena(tmp_path / "cand", {"open": 0.5, "pick": 0.8, "pour": 0.5}, 2)
    _, out, _ = _run(capsys, "compare", str(a), str(b), "--by-task", "--json")
    assert {t["verdict"] for t in json.loads(out)["tasks"]} == {"can't tell"}
    card, d = _both(capsys, "compare", str(a), str(b), *SCORE)
    assert (d["mode"], d["metric"], d["correction"]) == ("by_task", "score", "bonferroni")
    got = {t["task"]: t for t in d["tasks"]}
    assert len(got) == 3 and all(t["n"] == 48 for t in got.values())
    by = {next(k for k in ("open", "pick", "pour") if k in name): t for name, t in got.items()}
    assert (by["pick"]["verdict"], by["pour"]["verdict"]) == ("B better", "A better")
    assert by["open"]["verdict"] == "can't tell"
    for t in got.values():
        assert t["diff"] == pytest.approx(t["mean_b"] - t["mean_a"])
        assert t["diff_ci"][0] < t["diff"] < t["diff_ci"][1]
    assert card.startswith("### relia compare: cand vs base by task, mean score at baseline\n")
    assert "| Task | base | cand | Episodes | Change (95% CI) | Verdict |" in card
    assert f"| {by['pick']['mean_a']:.3f} | {by['pick']['mean_b']:.3f} | 48 | +" in card
    assert "all 3 tasks at once (Bonferroni)" in card and "| cand better |" in card


def test_text_shows_means_episodes_change_interval_and_verdict(tmp_path, capsys):
    fa, a = _suite(tmp_path, "a", {"t1": _noisy(1, 40, 0.3), "t2": _noisy(2, 40, 0.5)})
    fb, b = _suite(tmp_path, "b", {"t1": _noisy(3, 40, 0.7), "t2": _noisy(4, 40, 0.5)})
    code, out, _ = _run(capsys, "compare", str(fa), str(fb), *SCORE)
    assert code == 0 and "mean score" in out and "all 2 tasks at once (Bonferroni)" in out
    line = next(x for x in out.splitlines() if x.strip().startswith("t1"))
    r = per_task_scores(a, b)[0]
    assert f"{r.mean_a:.3f}" in line and f"{r.mean_b:.3f}" in line and "n=40" in line
    assert f"{r.diff * 100:+.0f} ({r.lo * 100:+.0f} to {r.hi * 100:+.0f})" in line
    assert line.endswith("b better")


def test_the_interval_is_bonferroni_over_the_shared_tasks(tmp_path):
    x, y = _noisy(1, 40, 0.4), _noisy(2, 40, 0.5)
    _, a = _suite(tmp_path, "a", {"t1": x, "t2": x, "t3": x, "only_a": x})
    _, b = _suite(tmp_path, "b", {"t1": y, "t2": y, "t3": y})
    rows = per_task_scores(a, b)
    assert [r.task for r in rows] == ["t1", "t2", "t3"]
    d, lo, hi, _ = score_diff(x, y, True, p=1 - 0.05 / 6)
    assert (rows[0].diff, rows[0].lo, rows[0].hi) == pytest.approx((d, lo, hi))
    one = per_task_scores([e for e in a if e.task == "t1"], [e for e in b if e.task == "t1"])[0]
    assert (one.lo, one.hi) == pytest.approx(compare_scores(x, y, True).diff_ci)
    assert (rows[0].hi - rows[0].lo) / (one.hi - one.lo) == pytest.approx(
        t_ppf(1 - 0.05 / 6, 39) / t_ppf(0.975, 39), rel=1e-3
    )


def test_wrong_calls_across_a_tied_suite_stay_within_alpha(tmp_path):
    rng, wrong, runs = random.Random(5), 0, 300
    for _ in range(runs):
        a, b = (
            [replace(ep(r, i, ok=False, task=f"t{t}"), score=rng.uniform(0, 1))
             for t in range(6) for i in range(30)]
            for r in "ab"
        )  # fmt: skip
        wrong += any(r.verdict != "can't tell" for r in per_task_scores(a, b))
    assert wrong / runs <= 0.05 + 0.03, wrong  # any of 6 tasks; alpha plus simulation slack


@pytest.mark.parametrize("n,verdict", [(5, "can't tell"), (29, "can't tell"), (30, "B better")])
def test_a_gap_with_no_spread_needs_30_episodes(tmp_path, capsys, n, verdict):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.2] * n, "t2": [0.5] * n})
    fb, _ = _suite(tmp_path, "b", {"t1": [0.5] * n, "t2": [0.5] * n})
    card, d = _both(capsys, "compare", str(fa), str(fb), *SCORE)
    assert d["tasks"][0]["verdict"] == verdict
    _, out, _ = _run(capsys, "compare", str(fa), str(fb), *SCORE)
    for text in (card, out):
        assert (f"t1: the scores have no spread, so {n} episodes can't settle it" in text) == (
            verdict == "can't tell"
        )


def test_one_episode_of_a_task_has_no_interval(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.0]})
    fb, _ = _suite(tmp_path, "b", {"t1": [1.0]})
    card, d = _both(capsys, "compare", str(fa), str(fb), *SCORE)
    t = d["tasks"][0]
    assert t["verdict"] == "can't tell" and t["diff_ci"] == [-1.0, 1.0] and t["diff"] == 1.0
    assert "t1: 1 episode has no spread to measure" in card


def test_repeated_starting_states_widen_the_interval(tmp_path):
    x, y = (
        _noisy(1, 40, 0.4),
        [min(1.0, v + 0.05 * (i % 4)) for i, v in enumerate(_noisy(1, 40, 0.4))],
    )
    plain = [_suite(tmp_path / "p", r, {"t": v})[1] for r, v in (("a", x), ("b", y))]
    again = [
        _suite(tmp_path / "c", r, {"t": v}, lambda i: {"start": i % 4})[1]
        for r, v in (("a", x), ("b", y))
    ]
    p, c = per_task_scores(*plain)[0], per_task_scores(*again)[0]
    assert c.diff == pytest.approx(p.diff) and c.hi - c.lo > 1.5 * (p.hi - p.lo)


def test_placements_that_share_seeds_stay_apart():
    a, b = (
        [replace(ep(r, 1, ok=False, task="t"), score=s, params={"placement": {"x": i}})
         for i, s in enumerate(v)]
        for r, v in (("a", [0.1, 0.2, 0.3]), ("b", [0.4, 0.4, 0.4]))
    )  # fmt: skip
    r = per_task_scores(a, b)[0]
    assert r.n == 3 and r.mean_a == pytest.approx(0.2)


def test_rows_without_a_score_count_by_success_and_are_said(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.2, None, 0.3, None] * 10})
    fb, _ = _suite(tmp_path, "b", {"t1": [0.8, 0.7, 0.9, 0.8] * 10})
    card, d = _both(capsys, "compare", str(fa), str(fb), *SCORE)
    assert d["score_fallback"] == {"a": 20, "b": 0}
    assert d["tasks"][0]["mean_a"] == pytest.approx(0.125)
    _, out, _ = _run(capsys, "compare", str(fa), str(fb), *SCORE)
    assert "20 of a's rows record no score" in card and "20 of a's rows record no score" in out


def test_a_side_with_no_scores_at_all_exits_2(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [None] * 10})
    fb, _ = _suite(tmp_path, "b", {"t1": [0.5] * 10})
    for pair in ((fa, fb), (fb, fa)):
        for flag in ([], ["--markdown"]):
            code, out, err = _run(capsys, "compare", *map(str, pair), *SCORE, *flag)
            assert code == 2 and out == "" and "a's 10 rows record no score" in err
        code, out, _ = _run(capsys, "compare", *map(str, pair), *SCORE, "--json")
        assert code == 2 and json.loads(out)["verdict"] == "error"


def test_scores_only_under_stress_do_not_count_as_baseline_scores(tmp_path, capsys):
    f = tmp_path / "a" / "episodes.jsonl"
    store.append(f, [ep("a", 1000 + i, task="t") for i in range(5)])
    store.append(
        f, [replace(ep("a", 1000 + i, "light", 0.5, task="t"), score=0.5) for i in range(5)]
    )
    fb, _ = _suite(tmp_path, "b", {"t": [0.5] * 5})
    code, _, err = _run(capsys, "compare", str(f), str(fb), *SCORE)
    assert code == 2 and "a's 5 rows record no score" in err


def test_no_shared_task_exits_2_in_every_output(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.5] * 5})
    fb, _ = _suite(tmp_path, "b", {"t2": [0.5] * 5})
    for flag in ([], ["--markdown"], ["--json"]):
        code, out, err = _run(capsys, "compare", str(fa), str(fb), *SCORE, *flag)
        assert code == 2 and "share no task at baseline" in out + err


def test_a_pipe_in_a_task_name_cannot_break_the_table(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"pick|place": [0.2] * 5})
    fb, _ = _suite(tmp_path, "b", {"pick|place": [0.4] * 5})
    card, _ = _both(capsys, "compare", str(fa), str(fb), *SCORE)
    assert r"| pick\|place | 0.200 | 0.400 | 5 | +20 points (+20 to +20) | can't tell |" in card


def test_success_by_task_keeps_its_json(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.5] * 5})
    assert main(["compare", str(fa), str(fa), "--by-task", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert set(d) == {"run_a", "run_b", "mode", "correction", "tasks", "notices", "setup_differs",
                      "completeness"}  # fmt: skip
    assert set(d["tasks"][0]) == {"task", "n", "k_a", "k_b", "diff", "diff_ci", "verdict"}


def test_by_task_score_with_sequential_is_refused(tmp_path, capsys):
    fa, _ = _suite(tmp_path, "a", {"t1": [0.5] * 5})
    code, _, err = _run(capsys, "compare", str(fa), str(fa), *SCORE, "--sequential")
    assert code == 2 and "pick one" in err


def test_a_stress_cell_is_refused_not_answered_with_the_baseline(tmp_path, capsys):
    fa, a = _suite(tmp_path, "a", {"t1": _noisy(1, 10, 0.4)})
    store.append(fa, [replace(e, axis="light", severity=0.5) for e in a])
    cell = ("--axis", "light", "--severity", "0.5")
    for flag in ([], ["--markdown"], ["--json"]):
        code, out, err = _run(capsys, "compare", str(fa), str(fa), *SCORE, *cell, *flag)
        assert code == 2 and "reads baseline episodes only" in out + err
    card, _ = _both(capsys, "compare", str(fa), str(fa), *SCORE)
    _, out, _ = _run(capsys, "compare", str(fa), str(fa), *SCORE)
    assert "at baseline" in card and "at baseline" in out

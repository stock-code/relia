"""Tester: partial credit. A row may carry a score in [0, 1] (stage progress, a scorer's value);
compare --metric score compares mean scores, and --sequential on scores is a betting e-process
that stays valid under peeking (Ville) and decides sooner than success alone when the policies
differ in progress (Snyder et al., "Beyond Binary Success", RSS 2026)."""

import json
import random
from dataclasses import replace

import pytest
from test_report import ep

from relia.cli import main
from relia.core import store
from relia.core.stats import compare_scores, sequential_paired, sequential_paired_scores


def _beta_pairs(rng, n, mean_a, mean_b, k=4.0):
    """Paired scores in [0, 1]: a shared episode difficulty, then each policy's own noise."""
    a, b = [], []
    for _ in range(n):
        hard = rng.betavariate(2, 2)
        a.append(
            min(1.0, max(0.0, rng.betavariate(mean_a * k, (1 - mean_a) * k) * 0.7 + 0.3 * hard))
        )
        b.append(
            min(1.0, max(0.0, rng.betavariate(mean_b * k, (1 - mean_b) * k) * 0.7 + 0.3 * hard))
        )
    return a, b


@pytest.mark.parametrize("every", [1, 10])
def test_no_difference_is_called_at_most_alpha_of_the_time_under_peeking(every):
    rng = random.Random(7)
    runs, wrong = 300, 0
    for _ in range(runs):
        a, b = _beta_pairs(rng, 200, 0.5, 0.5)
        wrong += sequential_paired_scores(a, b, check_every=every).decision != "can't tell yet"
    assert wrong / runs <= 0.05 + 0.02, wrong  # alpha plus simulation slack (300 runs)


def test_partial_credit_decides_sooner_than_success_alone():
    """B gets further on the episodes both fail, at the same success rate: binary success can't
    tell them apart, partial credit can."""
    rng = random.Random(3)
    sa, sb, a, b = [], [], [], []
    for _ in range(300):
        ok = rng.random() < 0.4
        sa.append(ok)
        sb.append(ok if rng.random() < 0.9 else not ok)
        a.append(1.0 if sa[-1] else rng.uniform(0.0, 0.5))
        b.append(1.0 if sb[-1] else rng.uniform(0.3, 0.9))
    binary = sequential_paired(sa, sb)
    scores = sequential_paired_scores(a, b)
    assert scores.decision == "B better", scores.sentence
    assert binary.stopped_at is None or scores.stopped_at < binary.stopped_at
    assert "mean score" in scores.sentence


def test_a_clear_gap_is_called_with_its_direction():
    rng = random.Random(1)
    a, b = _beta_pairs(rng, 200, 0.7, 0.4)
    s = sequential_paired_scores(a, b, names=("old", "new"))
    assert s.decision == "A better" and s.sentence.startswith("old is better")


def test_compare_scores_interval_and_decisions():
    rng = random.Random(2)
    a, b = _beta_pairs(rng, 400, 0.4, 0.6)
    v = compare_scores(a, b, paired=True)
    assert v.decision == "B better" and v.diff_ci[0] > 0 and v.diff_ci[0] < v.diff < v.diff_ci[1]
    a, b = _beta_pairs(rng, 2000, 0.5, 0.5)
    assert compare_scores(a, b, paired=True, margin=0.05).decision == "no meaningful difference"
    a, b = [0.4, 0.6] * 10, [0.62, 0.42] * 10  # a 2-point gap in noise of 20
    v = compare_scores(a, b, paired=True)
    assert v.decision == "can't tell yet" and v.more_trials and "mean score" in v.sentence
    v = compare_scores([0.2] * 30, [0.8] * 30, paired=False)
    assert v.decision == "B better"


def test_the_interval_covers_the_true_gap_about_95_percent_of_the_time():
    rng = random.Random(11)
    hit = 0
    for _ in range(300):
        a, b = _beta_pairs(rng, 60, 0.5, 0.5)
        lo, hi = compare_scores(a, b, paired=True).diff_ci
        hit += lo <= 0 <= hi
    assert hit / 300 >= 0.92, hit


def test_rows_without_a_score_read_as_before_and_bad_scores_are_refused(tmp_path):
    f = tmp_path / "r" / "episodes.jsonl"
    store.append(f, [ep("r", 1, ok=True), replace(ep("r", 2, ok=False), score=0.4)])
    rows = store.read(f)
    assert rows[0].score is None and store.score(rows[0]) == 1.0 and store.score(rows[1]) == 0.4
    for bad in (1.5, -0.1, float("nan"), "x"):
        g = tmp_path / f"bad{bad}" / "episodes.jsonl"
        g.parent.mkdir()
        g.write_text(json.dumps({**json.loads(f.read_text().splitlines()[0]), "score": bad}) + "\n")
        with pytest.raises(store.BadRows, match="score"):
            store.read(g)


def _scored(tmp_path, name, scores, seed0=1000):
    rows = [replace(ep(name, seed0 + i, ok=s >= 1.0), score=s) for i, s in enumerate(scores)]
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, rows)
    return f


def test_compare_metric_score_text_and_json(tmp_path, capsys):
    rng = random.Random(5)
    a, b = _beta_pairs(rng, 150, 0.35, 0.6)
    fa, fb = _scored(tmp_path, "a", a), _scored(tmp_path, "b", b)
    assert main(["compare", str(fa), str(fb), "--metric", "score"]) == 0
    out = capsys.readouterr().out
    assert "b is better than a" in out and "mean score" in out
    assert main(["compare", str(fa), str(fb), "--metric", "score", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "score" and got["verdict"] == "B better" and got["paired"]
    assert got["mean_a"] == pytest.approx(sum(a) / len(a)) and got["n_a"] == 150
    assert got["score_fallback"] == {"a": 0, "b": 0}
    assert main(["compare", str(fa), str(fb), "--metric", "score", "--sequential", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["mode"] == "sequential" and got["metric"] == "score" and got["stopped_at"]


def test_rows_without_scores_fall_back_to_success_and_say_so(tmp_path, capsys):
    fa = tmp_path / "a" / "episodes.jsonl"
    store.append(fa, [ep("a", 1000 + i, ok=i % 2 == 0) for i in range(40)])
    fb = _scored(tmp_path, "b", [0.5] * 40)
    assert main(["compare", str(fa), str(fb), "--metric", "score"]) == 0
    out = capsys.readouterr().out
    assert "40 of a's rows record no score" in out
    assert main(["compare", str(fa), str(fb), "--json"]) == 0  # default stays binary, unchanged
    assert "metric" not in json.loads(capsys.readouterr().out)


def test_metric_score_with_by_task_is_refused(tmp_path, capsys):
    fa = _scored(tmp_path, "a", [0.5] * 10)
    assert main(["compare", str(fa), str(fa), "--by-task", "--metric", "score"]) == 2


def test_csv_score_column_is_read_and_checked(tmp_path):
    from relia.core.importer import import_csv

    f = tmp_path / "e.csv"
    f.write_text("seed,success,score\n1,1,1.0\n2,0,0.6\n3,0,\n")
    rows = import_csv(f, "r")
    assert [r.score for r in rows] == [1.0, 0.6, None]
    f.write_text("seed,success,score\n1,1,1.4\n")
    with pytest.raises(ValueError, match="score"):
        import_csv(f, "r")


def test_inspect_robots_keeps_the_scorer_value_in_0_1(tmp_path):
    from relia.core.importer import inspect_robots_rows

    d = {"eval": {"task": "t", "policy": "p"}, "results": {"scores": [{"name": "progress"}]},
         "samples": [{"scene_id": "s", "epochs": [{"progress": 0.75}, {"progress": 1.0},
                                                   {"progress": 3.0}]}]}  # fmt: skip
    rows = inspect_robots_rows(d, "r", "progress", 1.0)
    assert [r.score for r in rows] == [0.75, 1.0, None]  # 3.0 is not a score in [0, 1]


def test_a_row_without_a_score_is_written_without_the_key(tmp_path):
    f = tmp_path / "r" / "episodes.jsonl"
    store.append(f, [ep("r", 1, ok=True), replace(ep("r", 2, ok=False), score=0.4)])
    first, second = (json.loads(x) for x in f.read_text().splitlines())
    assert "score" not in first and second["score"] == 0.4  # 0.1.6 and older still read `first`


def test_too_few_pairs_never_call_a_winner():
    assert compare_scores([0.2], [0.6], paired=True).decision == "can't tell yet"
    assert compare_scores([0.2], [0.9], paired=False).decision == "can't tell yet"


def test_small_samples_use_exact_t_quantiles():
    from relia.core.stats import _t975

    for df, t in ((1, 12.706), (2, 4.303), (3, 3.182), (10, 2.228), (30, 2.042)):
        assert _t975(df) == pytest.approx(t, abs=0.002)
    # 3 pairs with differences 0.3, 0.5, 0.7: mean 0.5, sd 0.2, exact half-width 0.497
    v = compare_scores([0.1, 0.1, 0.1], [0.4, 0.6, 0.8], paired=True)
    assert v.diff_ci[0] == pytest.approx(0.5 - 4.303 * 0.2 / 3**0.5, abs=0.002)


def test_sequential_score_text_says_when_setups_differ(tmp_path, capsys):
    rng = random.Random(5)
    a, b = _beta_pairs(rng, 100, 0.3, 0.7)
    fa = _scored(tmp_path, "a", a)
    rows = [replace(ep("b", 1000 + i, ok=s >= 1.0), score=s, setup={"lerobot": "9.9"})
            for i, s in enumerate(b)]  # fmt: skip
    fb = tmp_path / "b" / "episodes.jsonl"
    store.append(fb, rows)
    assert main(["compare", str(fa), str(fb), "--metric", "score", "--sequential"]) == 0
    assert "Setup differs" in capsys.readouterr().out


@pytest.mark.parametrize("paired", [True, False])
def test_scores_with_no_spread_need_30_episodes_before_a_verdict(paired):
    # two episodes whose score gaps are all the same give a zero-width interval: that is not
    # proof, so below 30 per policy it stays "can't tell yet", as the gate's floor does
    for n in (2, 5, 29):
        v = compare_scores([0.2] * n, [0.5] * n, paired=paired)
        assert v.decision == "can't tell yet", (n, v.sentence)
        assert "no spread" in v.sentence and "at least 30" in v.sentence
        same = compare_scores([0.4] * n, [0.4] * n, paired=paired)
        assert same.decision == "can't tell yet", (n, same.sentence)
    assert compare_scores([0.2] * 30, [0.5] * 30, paired=paired).decision == "B better"
    # float noise is no spread either: 0.5 - 0.2 and 0.7 - 0.4 differ only in the last bit
    v = compare_scores([0.2, 0.4], [0.5, 0.7], paired=True)
    assert v.decision == "can't tell yet", v.sentence
    # nor is a spread too small to print: gaps 0.3 and 0.3000001 read "+30 to +30"
    v = compare_scores([0.1, 0.1], [0.4, 0.4000001], paired=True)
    assert v.decision == "can't tell yet", v.sentence
    # a spread on either side is measured as before
    assert compare_scores([0.2, 0.4] * 3, [0.5, 0.7] * 3, paired=False).decision != "can't tell yet"


def test_gate_score_floor_ignores_float_noise(tmp_path, capsys):
    from relia.core.gate import gate

    def rows(run, scores):
        return [replace(ep(run, seed=i), score=s) for i, s in enumerate(scores)]

    v = gate(rows("main", [0.5, 0.7]), rows("cand", [0.2, 0.4]), metric="score")
    assert v.ok and "no spread" in "\n".join(v.lines), v.lines

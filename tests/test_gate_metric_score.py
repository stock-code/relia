"""Tester: relia gate --metric score fails a build only when the candidate's mean partial credit
in [0, 1] is clearly lower in some cell (family-wise interval, as with success), and reads
IsaacLab-Arena output directly. A side that records no score at all can't be gated on score."""

import json
import random

import pytest
from test_import_isaaclab_arena import _write

from relia.cli import main
from relia.core import store
from relia.core.stats import _T975, t_ppf


def rows(tmp_path, name, scores, success=None, seed0=1000, axis="baseline", sev=0.0):
    eps = [
        store.Episode(run=name, policy=name, env="e", task="t", seed=seed0 + i, axis=axis,
                      severity=sev, success=(s >= 0.5) if success is None else success[i],
                      steps=1, rewards=[], score=s)
        for i, s in enumerate(scores)
    ]  # fmt: skip
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f


def scores(seed, n, mean):
    rng = random.Random(seed)
    return [min(1.0, max(0.0, rng.gauss(mean, 0.15))) for _ in range(n)]


def test_t_quantiles_match_the_table_and_the_normal_limit():
    for df, t in enumerate(_T975, 1):
        assert t_ppf(0.975, df) == pytest.approx(t, abs=2e-3)
    assert t_ppf(0.995, 10) == pytest.approx(3.169, abs=2e-3)
    assert t_ppf(0.975, 1e9) == pytest.approx(1.95996, abs=1e-4)


def test_a_clearly_lower_score_fails_the_gate_even_with_equal_success(tmp_path, capsys):
    ok = [True] * 60
    a = rows(tmp_path, "main", scores(1, 60, 0.8), ok)
    b = rows(tmp_path, "pr", scores(2, 60, 0.55), ok)
    assert main(["gate", str(a), str(b)]) == 0  # success can't see it
    capsys.readouterr()
    assert main(["gate", str(a), str(b), "--metric", "score"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL") and "mean score" in out and "REGRESSION" in out


def test_an_equal_score_passes_and_a_close_one_is_unsettled(tmp_path, capsys):
    a = rows(tmp_path, "main", scores(1, 80, 0.7))
    b = rows(tmp_path, "same", [min(1.0, s + 0.01) for s in scores(1, 80, 0.7)])
    assert main(["gate", str(a), str(b), "--metric", "score"]) == 0
    assert capsys.readouterr().out.startswith("PASS")
    c = rows(tmp_path, "close", scores(3, 12, 0.62), seed0=1000)
    assert main(["gate", str(a), str(c), "--metric", "score", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["metric"] == "score" and got["verdict"] == "pass"
    cell = got["cells"][0]
    assert {"mean_main", "mean_candidate", "diff_ci", "n_main"} <= set(cell)
    assert cell["verdict"] in ("unsettled", "ok")


def test_json_records_the_metric_on_success_too(tmp_path, capsys):
    a = rows(tmp_path, "main", scores(1, 40, 0.7))
    assert main(["gate", str(a), str(a), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["metric"] == "success"


def test_a_side_with_no_scores_is_bad_input(tmp_path, capsys):
    a = rows(tmp_path, "main", scores(1, 40, 0.7))
    eps = [store.Episode(run="pr", policy="pr", env="e", task="t", seed=1000 + i,
                         axis="baseline", severity=0.0, success=True, steps=1, rewards=[])
           for i in range(40)]  # fmt: skip
    store.append(tmp_path / "pr" / "episodes.jsonl", eps)
    assert main(["gate", str(a), str(tmp_path / "pr"), "--metric", "score"]) == 2
    assert "records no score" in capsys.readouterr().err
    assert main(["gate", str(a), str(tmp_path / "pr"), "--metric", "score", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "error"


def test_rows_partly_without_a_score_say_so(tmp_path, capsys):
    a = rows(tmp_path, "main", scores(1, 40, 0.7))
    eps = store.read(a)
    eps[0].score = None
    b = tmp_path / "b" / "episodes.jsonl"
    store.append(b, [store.Episode(**{**e.__dict__, "run": "b", "policy": "b"}) for e in eps])
    assert main(["gate", str(a), str(b), "--metric", "score"]) == 0
    assert "1 of b's rows record no score" in capsys.readouterr().out


def _arena(folder, means, seed):
    rng = random.Random(seed)
    recs = []
    for i, m in enumerate(means):
        s = min(1.0, max(0.0, rng.gauss(m, 0.1)))
        recs.append({"job_name": "pick", "env_id": i % 8, "episode_in_env": i // 8, "seed": 7,
                     "success": True, "episode_length": 50,
                     "progress": {"overall_score": s}})  # fmt: skip
    return _write(folder / "pick" / "episode_results.jsonl", recs).parent.parent


def test_isaaclab_arena_folders_gate_on_score_directly(tmp_path, capsys):
    a = _arena(tmp_path / "base", [0.85] * 64, 1)
    b = _arena(tmp_path / "cand", [0.6] * 64, 2)
    assert main(["gate", str(a), str(b)]) == 0
    capsys.readouterr()
    assert main(["gate", str(a), str(b), "--metric", "score", "--json"]) == 1
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == "fail" and got["cells"][0]["paired"] is True


def test_a_few_episodes_with_no_spread_never_fail_the_build(tmp_path, capsys):
    a = rows(tmp_path, "main", [1.0, 1.0])
    b = rows(tmp_path, "pr", [0.9, 0.9])
    assert main(["gate", str(a), str(b), "--metric", "score", "--json"]) == 0
    cell = json.loads(capsys.readouterr().out)["cells"][0]
    assert cell["verdict"] == "unsettled"
    c = rows(tmp_path, "c", [1.0] * 40)
    d = rows(tmp_path, "d", [0.9] * 40)
    assert main(["gate", str(c), str(d), "--metric", "score"]) == 1  # 40 pairs: clear enough

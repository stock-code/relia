"""The inspect-robots analyzer: `inspect-robots analyze relia LOG...` gives relia's verdicts.

No inspect-robots, torch or network here: logs are inspect-robots 1.0.0-shaped JSON, and the
`AnnotatedLog` views are stand-ins with the same fields (`path`, `log`, `annotations`)."""

import json
import subprocess
import sys
import tomllib
import types
from dataclasses import dataclass
from pathlib import Path

from relia.core.inspect_plugin import ReliaAnalyzer

ROOT = Path(__file__).resolve().parents[1]


def _log(scores_by_scene, checkpoint="ckpt", task="cubepick-reach"):
    return {
        "version": 1,
        "status": "success",
        "eval": {
            "task": task,
            "policy": "scripted",
            "policy_checkpoint": checkpoint,
            "embodiment": "cubepick",
            "embodiment_info": {"is_simulated": True},
            "seed": 0,
            "inspect_robots_version": "1.0.0",
            "rubrics": [
                {"name": "success_at_end", "kind": "capability", "scorer": "success_at_end"}
            ],
        },
        "samples": [
            {
                "scene_id": scene,
                "instruction": "reach the cube",
                "epochs": [{} if s is None else {"success_at_end": s} for s in scores],
                "termination_reasons": ["success" if s == 1.0 else "max_steps" for s in scores],
                "events": [[] for _ in scores],
            }
            for scene, scores in scores_by_scene.items()
        ],
        "results": {},
    }


@dataclass(frozen=True)
class Annotated:  # inspect_robots.analyzer.AnnotatedLog's fields
    path: Path
    log: object
    annotations: tuple = ()


def _item(tmp_path, name, scores_by_scene, **kw):
    log = _log(scores_by_scene, **kw)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(log))
    return Annotated(path, log)


def _ok(n_ok, n):
    return [1.0] * n_ok + [0.0] * (n - n_ok)


def test_one_log_gives_its_rate_with_an_interval_and_a_card(tmp_path):
    a = ReliaAnalyzer().analyze([_item(tmp_path, "run", {"s0": _ok(14, 20)}, checkpoint="pi0")])
    assert a.name == "relia"
    run = a.data["runs"][0]
    assert (run["run"], run["k"], run["n"]) == ("pi0", 14, 20)
    assert run["rate"] == 0.7 and run["ci"][0] < 0.7 < run["ci"][1]
    assert "70%" in a.text and "n=20" in a.text
    card = a.files["reliability-card.md"]
    assert "## Reliability card" in card and "| pi0 |" in card
    assert "termination reasons each run stated" in card and "rule-based" not in card
    assert "`inspect-robots analyze relia LOG.json ...`" in card and "relia report" not in card
    json.dumps(a.data)


def test_two_logs_get_a_paired_verdict_and_a_sequential_check(tmp_path):
    a_scores = _ok(5, 40)
    b_scores = _ok(30, 40)
    an = _item(tmp_path, "base", {"s0": a_scores}, checkpoint="base")
    bn = _item(tmp_path, "tuned", {"s0": b_scores}, checkpoint="tuned")
    a = ReliaAnalyzer().analyze([an, bn])
    h = a.data["head_to_head"]
    assert (h["run_a"], h["run_b"], h["paired"], h["pairs"]) == ("base", "tuned", True, 40)
    assert h["decision"] == "B better" and h["diff"] == 25 / 40
    assert 0 < h["diff_ci"][0] < h["diff_ci"][1]
    assert h["p_value"] < 0.001  # exact McNemar: 25 discordant pairs, all one way
    assert h["more_trials"] is None
    assert h["sequential"]["decision"] == "B better" and h["sequential"]["stopped_at"]
    assert "tuned is better than base" in a.text
    json.dumps(a.data)


def test_a_close_pair_says_how_many_more_trials_would_settle_it(tmp_path):
    a = ReliaAnalyzer().analyze(
        [
            _item(tmp_path, "a", {"s0": _ok(10, 20)}),
            _item(tmp_path, "b", {"s0": _ok(12, 20)}),
        ]
    )
    h = a.data["head_to_head"]
    assert h["decision"] == "can't tell yet" and h["more_trials"] > 0
    assert "more episodes" in a.text


def test_runs_are_named_by_policy_and_told_apart_when_they_share_one(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = ReliaAnalyzer().analyze(
        [
            _item(tmp_path / "x", "log", {"s0": _ok(3, 10)}),
            _item(tmp_path / "y", "log", {"s0": _ok(9, 10)}),
        ]
    )
    names = [r["run"] for r in a.data["runs"]]
    assert names == ["ckpt (x/log)", "ckpt (y/log)"]
    assert a.data["head_to_head"]["pairs"] == 10
    a = ReliaAnalyzer().analyze(
        [_item(tmp_path, "a", {"s0": [1.0]}), _item(tmp_path, "b", {"s0": [0.0]}, checkpoint="v2")]
    )
    assert [r["run"] for r in a.data["runs"]] == ["ckpt", "v2"]


def test_three_logs_are_ranked_with_rank_ranges(tmp_path):
    items = [
        _item(tmp_path, name, {"s0": _ok(k, 30), "s1": _ok(k, 30)}, checkpoint=name)
        for name, k in (("low", 5), ("mid", 15), ("high", 28))
    ]
    a = ReliaAnalyzer().analyze(items)
    order = [p["policy"] for p in a.data["rank"]["places"]]
    assert order == ["high", "mid", "low"]
    assert all(len(p["rank_range"]) == 2 for p in a.data["rank"]["places"])
    assert a.data["rank"]["paired"] is True
    assert "head_to_head" not in a.data
    assert "Rank" in a.text and "high" in a.text
    json.dumps(a.data)


def test_logs_of_different_tasks_are_not_compared(tmp_path):
    a = ReliaAnalyzer().analyze(
        [
            _item(tmp_path, "a", {"s0": _ok(3, 10)}, task="reach"),
            _item(tmp_path, "b", {"s0": _ok(9, 10)}, task="stack"),
        ]
    )
    assert a.data["head_to_head"] is None
    assert "different tasks" in a.text


def test_unscored_and_empty_logs_get_a_message_not_a_crash(tmp_path):
    errored = _item(tmp_path, "errored", {"s0": [None, None]})
    a = ReliaAnalyzer().analyze([errored])
    assert a.data["runs"] == [] and "no scored trials" in a.text
    assert a.files == {}
    no_samples = Annotated(tmp_path / "empty.json", {**_log({}), "samples": []})
    a = ReliaAnalyzer().analyze([no_samples])
    assert a.data["runs"] == [] and "empty" in a.text
    no_spec = Annotated(tmp_path / "nospec.json", {"samples": [{"epochs": [{}]}]})
    a = ReliaAnalyzer().analyze([no_spec])
    assert a.data["runs"] == [] and "can't read it" in a.text
    a = ReliaAnalyzer().analyze([])
    assert a.data["runs"] == [] and a.text.strip()


def test_one_bad_log_does_not_hide_the_others(tmp_path):
    good = _item(tmp_path, "good", {"s0": _ok(4, 5)}, checkpoint="good")
    log = _log({"s0": [1.0]})
    log["eval"]["rubrics"] = [{"name": "operator", "kind": "capability"}]  # scores not there
    bad = Annotated(tmp_path / "bad.json", log)
    a = ReliaAnalyzer().analyze([good, bad])
    assert [r["run"] for r in a.data["runs"]] == ["good"]
    assert "bad" in a.text and a.data["skipped"][0]["log"].endswith("bad.json")


def test_it_reads_the_rescored_log_and_returns_inspect_robots_analysis(tmp_path, monkeypatch):
    """An operator re-judgement changes which trials count: relia must see what inspect-robots
    shows, so it re-scores the loaded log with the log's annotations before reading it."""
    stored = _log({"s0": [0.0, 0.0, 0.0, 0.0]})

    class Log:  # an EvalLog: not a dict, has to_dict
        def to_dict(self):
            return stored

    rejudged = json.loads(json.dumps(stored))
    rejudged["samples"][0]["epochs"][0] = {"success_at_end": 1.0}
    seen = {}

    def rescore(log, annotations):
        seen["annotations"] = annotations
        out = Log()
        out.to_dict = lambda: rejudged
        return out

    @dataclass(frozen=True)
    class Analysis:
        name: str
        text: str
        data: dict
        files: dict

    pkg = types.ModuleType("inspect_robots")
    mod = types.ModuleType("inspect_robots.analyzer")
    mod.rescore, mod.Analysis = rescore, Analysis
    pkg.analyzer = mod
    monkeypatch.setitem(sys.modules, "inspect_robots", pkg)
    monkeypatch.setitem(sys.modules, "inspect_robots.analyzer", mod)
    a = ReliaAnalyzer().analyze([Annotated(tmp_path / "run.json", Log(), ("edit",))])
    assert isinstance(a, Analysis)
    assert seen["annotations"] == ("edit",)
    assert a.data["runs"][0]["k"] == 1


def test_imports_without_inspect_robots_and_registers_its_entry_point():
    code = (
        "import sys; import relia.core.inspect_plugin, relia.inspect_plugin; "
        "assert 'inspect_robots' not in sys.modules; assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    eps = meta["project"]["entry-points"]["inspect_robots.analyzers"]
    assert eps == {"relia": "relia.core.inspect_plugin:ReliaAnalyzer"}


def test_ci_runs_the_analyzer_inside_released_inspect_robots():
    """The tests here use stand-ins; CI also runs relia inside inspect-robots as released."""
    import os

    wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    job = wf[wf.index("  inspect-robots:") :]
    assert '"inspect-robots>=1.0.0"' in job and "scripts/inspect-robots-smoke.sh" in job
    script = ROOT / "scripts" / "inspect-robots-smoke.sh"
    assert os.access(script, os.X_OK)
    text = script.read_text()
    assert "inspect-robots analyze relia" in text and "reliability-card.md" in text


# ---- partial-credit [0, 1] scores (rubrics that give 0.25, 0.5, ...) -------------------------


def _wobble(mean, n, phase=0.0):
    """N partial-credit scores around MEAN, none of them 0 or 1."""
    import math

    return [round(mean + 0.1 * math.sin(i + phase), 4) for i in range(n)]


def test_binary_logs_get_no_score_fields(tmp_path):
    items = [_item(tmp_path, n, {"s0": _ok(k, 20)}, checkpoint=n) for n, k in (("a", 5), ("b", 15))]
    a = ReliaAnalyzer().analyze(items)
    assert all("mean_score" not in r and "score_ci" not in r for r in a.data["runs"])
    assert "score" not in a.data["head_to_head"] and "rank_score" not in a.data
    assert "mean score" not in a.text.lower()
    assert "mean score" not in a.files["reliability-card.md"].lower()


def test_two_partial_credit_logs_that_tie_on_success_differ_on_mean_score(tmp_path):
    an = _item(tmp_path, "base", {"s0": _wobble(0.35, 40)}, checkpoint="base")
    bn = _item(tmp_path, "tuned", {"s0": _wobble(0.75, 40, 1.0)}, checkpoint="tuned")
    a = ReliaAnalyzer().analyze([an, bn])
    runs = {r["run"]: r for r in a.data["runs"]}
    assert runs["base"]["k"] == runs["tuned"]["k"] == 0  # binary success ties at 0/40
    assert abs(runs["base"]["mean_score"] - 0.35) < 0.02
    assert abs(runs["tuned"]["mean_score"] - 0.75) < 0.02
    lo, hi = runs["base"]["score_ci"]
    assert lo < runs["base"]["mean_score"] < hi
    h = a.data["head_to_head"]
    assert h["decision"] != "B better"  # success alone can't see it
    s = h["score"]
    assert s["decision"] == "B better" and s["paired"] is True and s["pairs"] == 40
    assert 0.3 < s["diff"] < 0.5 and 0 < s["diff_ci"][0] < s["diff_ci"][1]
    assert "base's mean score is 0.35" in a.text
    assert s["sentence"] in a.text and h["sentence"] in a.text
    assert "Mean score" in a.files["reliability-card.md"]
    json.dumps(a.data)


def test_a_few_equal_gaps_cannot_settle_mean_score(tmp_path):
    an = _item(tmp_path, "a", {"s0": [0.2, 0.2, 0.2]}, checkpoint="a")
    bn = _item(tmp_path, "b", {"s0": [0.5, 0.5, 0.5]}, checkpoint="b")
    s = ReliaAnalyzer().analyze([an, bn]).data["head_to_head"]["score"]
    assert s["decision"] == "can't tell yet" and "no spread" in s["sentence"]


def test_three_partial_credit_logs_are_ranked_on_mean_score(tmp_path):
    items = [
        _item(tmp_path, name, {"s0": _wobble(m, 40, i)}, checkpoint=name)
        for i, (name, m) in enumerate((("low", 0.3), ("mid", 0.5), ("high", 0.8)))
    ]
    a = ReliaAnalyzer().analyze(items)
    places = a.data["rank_score"]["places"]
    assert [p["policy"] for p in places] == ["high", "mid", "low"]
    assert abs(places[0]["mean"] - 0.8) < 0.02 and places[0]["ci"][0] < 0.8 < places[0]["ci"][1]
    assert "Rank on mean score" in a.text
    assert [p["policy"] for p in a.data["rank"]["places"]]  # the success rank is still there
    json.dumps(a.data)


def test_one_partial_credit_log_mixed_with_binary_ones_turns_scores_on(tmp_path):
    an = _item(tmp_path, "bin", {"s0": _ok(10, 20)}, checkpoint="bin")
    bn = _item(tmp_path, "part", {"s0": _wobble(0.5, 20)}, checkpoint="part")
    a = ReliaAnalyzer().analyze([an, bn])
    runs = {r["run"]: r for r in a.data["runs"]}
    assert runs["bin"]["mean_score"] == 0.5 and runs["part"]["mean_score"] is not None
    assert "score" in a.data["head_to_head"]

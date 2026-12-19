"""Importing inspect-robots EvalLogs: relia's paired comparison and gate on real-robot or sim
trials run with Robocurve's framework. Fixtures mirror inspect-robots 1.0.0's saved log."""

import json

import pytest

from relia.cli import main
from relia.core import setup
from relia.core.importer import import_inspect_robots


def _log(tmp_path, name, epochs_by_scene, seed=0, checkpoint="ckpt", reasons=None, simulated=True):
    samples = []
    for i, (scene, scores) in enumerate(epochs_by_scene.items()):
        samples.append(
            {
                "scene_id": scene,
                "instruction": "reach the cube",
                "epochs": [{} if s == "error" else {"success_at_end": s} for s in scores],
                "termination_reasons": (reasons or {}).get(scene)
                or ["success" if s == 1.0 else "max_steps" for s in scores],
                "events": [
                    [{"kind": "reset", "data": {"seed": 1000 * i + e}}] for e in range(len(scores))
                ],
            }
        )
    log = {
        "version": 1,
        "status": "success",
        "eval": {
            "task": "cubepick-reach",
            "policy": "scripted",
            "policy_checkpoint": checkpoint,
            "embodiment": "cubepick",
            "embodiment_info": {"is_simulated": simulated},
            "seed": seed,
            "inspect_robots_version": "1.0.0",
            "environment_id": None,
            "environment_revision": None,
            "rubrics": [
                {"name": "success_at_end", "kind": "capability", "scorer": "success_at_end"}
            ],
        },
        "samples": samples,
        "results": {},
    }
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps(log))
    return f


def test_one_row_per_scene_and_epoch_with_stated_failure_reasons(tmp_path):
    f = _log(
        tmp_path,
        "a",
        {"layout-0": [1.0, 0.0], "layout-1": [1.0, 1.0]},
        reasons={"layout-0": ["success", "give_up"]},
    )
    rows = import_inspect_robots(f, "a")
    assert [(r.task, r.seed, r.success, r.label) for r in rows] == [
        ("cubepick-reach/layout-0", 0, True, None),
        ("cubepick-reach/layout-0", 1, False, "ended: give_up"),
        ("cubepick-reach/layout-1", 0, True, None),
        ("cubepick-reach/layout-1", 1, True, None),
    ]
    r = rows[1]
    assert (r.policy, r.env, r.params["reset_seed"]) == ("ckpt", "cubepick", 1)
    assert r.setup["source"] == "inspect-robots" and r.setup["eval_seed"] == 0


def test_abstained_and_errored_trials_are_skipped(tmp_path):
    f = _log(tmp_path, "a", {"layout-0": [1.0, None, "error", 0.0]})
    rows = import_inspect_robots(f, "a")
    assert [(r.seed, r.success) for r in rows] == [(0, True), (3, False)]


def test_threshold_turns_partial_credit_into_success(tmp_path):
    f = _log(tmp_path, "a", {"layout-0": [0.6, 0.9]})
    assert [r.success for r in import_inspect_robots(f, "a")] == [False, False]
    assert [r.success for r in import_inspect_robots(f, "a", threshold=0.5)] == [True, True]


def test_unknown_scorer_is_refused(tmp_path):
    f = _log(tmp_path, "a", {"layout-0": [1.0]})
    with pytest.raises(ValueError, match="no scorer 'grasp'"):
        import_inspect_robots(f, "a", scorer="grasp")


def test_different_eval_seeds_show_as_a_setup_difference(tmp_path):
    a = import_inspect_robots(_log(tmp_path, "a", {"s": [1.0]}, seed=0), "a")
    b = import_inspect_robots(_log(tmp_path, "b", {"s": [1.0]}, seed=7), "b")
    assert "eval_seed 0 vs 7" in setup.differences(a, b)


def test_cli_imports_an_eval_log_and_compares_paired(tmp_path, capsys):
    good = {f"layout-{i}": [1.0, 1.0, 1.0] for i in range(15)}
    slow = {f"layout-{i}": [1.0 if i < 3 else 0.0] * 3 for i in range(15)}
    for name, scenes in [("fast", good), ("slow", slow)]:
        f = _log(tmp_path, name, scenes)
        assert main(["import", str(f), "--name", name, "--out", str(tmp_path / "runs" / name)]) == 0
    assert "inspect-robots" in capsys.readouterr().out
    a, b = (tmp_path / "runs" / n / "episodes.jsonl" for n in ("slow", "fast"))
    assert main(["compare", str(a), str(b)]) == 0
    assert "fast is better" in capsys.readouterr().out
    assert main(["verify", str(a)]) == 2

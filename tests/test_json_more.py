"""check-eval and rank speak JSON like compare and gate; check-view keeps exit 1 for a finding."""

import json
import sys
import types

import pytest
from test_preflight import LIBERO, SMOLVLA_LIBERO
from test_report import ep

from relia import cli
from relia.cli import main
from relia.core import store


def _cfg(tmp_path):
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps(SMOLVLA_LIBERO))
    return " ".join([LIBERO[0], f"--policy.path={cfg}", *LIBERO[2:]])


def test_check_eval_json_matches_the_text_and_keeps_exit_codes(tmp_path, capsys):
    cmd = _cfg(tmp_path)
    assert main(["check-eval", cmd]) == 0
    text = capsys.readouterr().out
    assert main(["check-eval", cmd, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "warnings" and d["exit_code"] == 0 and d["policy"].endswith("ckpt")
    assert [w["line"] for w in d["warnings"]] == [ln for ln in text.splitlines() if ln[:2] == "- "]
    assert {"#5185", "#4614"} <= {w["issue"] for w in d["warnings"]}
    assert main(["check-eval", cmd, "--json", "--strict"]) == 1
    assert json.loads(capsys.readouterr().out)["exit_code"] == 1


def test_check_eval_json_clean_and_errors(tmp_path, capsys):
    cfg = tmp_path / "act"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"type": "act"}))
    clean = f"lerobot-eval --policy.path={cfg} --env.type=aloha --env.task=AlohaTransferCube-v0"
    assert main(["check-eval", clean, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "ok" and d["warnings"] == []
    for bad in ["lerobot-eval --env.type=libero", "lerobot-eval --policy.path='x",
                f"lerobot-eval --policy.path={tmp_path / 'none'}"]:  # fmt: skip
        assert main(["check-eval", bad, "--json"]) == 2, bad
        e = json.loads(capsys.readouterr().out)
        assert e["verdict"] == "error" and e["exit_code"] == 2 and e["error"], bad


@pytest.fixture
def two_runs(tmp_path):
    store.append(
        tmp_path / "a" / "episodes.jsonl", [ep("a", i, ok=i % 10 != 0) for i in range(100)]
    )
    store.append(tmp_path / "b" / "episodes.jsonl", [ep("b", i, ok=i % 2 == 0) for i in range(100)])
    return tmp_path


def test_check_eval_bad_input_says_relia_on_stderr(capsys):
    assert main(["check-eval", "lerobot-eval --env.type=libero"]) == 2
    assert capsys.readouterr().err.startswith("relia: ")


def test_rank_json_matches_the_ranking(two_runs, capsys):
    a, b = str(two_runs / "a"), str(two_runs / "b")
    assert main(["rank", a, b, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    first, second = d["rows"]
    assert first["policy"] == "a" and first["rank"] == 1 and second["rank"] == 2
    assert first["n"] == 100 and first["mean"] == pytest.approx(0.9)
    assert len(first["ci"]) == 2 and first["separated"] is True and len(first["gap_ci"]) == 2
    assert second["separated"] is None and second["gap_ci"] is None
    assert d["clearly_ahead"] == 1 and d["total_pairs"] == 1 and d["paired"] is True
    assert d["skipped"] == 0 and d["notices"] == [] and d["same_groups"] is True


def test_rank_bad_input_is_exit_2(two_runs, capsys):
    a = str(two_runs / "a")
    (two_runs / "x.csv").write_text("policy,score\na,1\n")
    for argv in [["rank", a, str(two_runs / "missing")], ["rank", a],
                 ["rank", a, str(two_runs / "x.csv")]]:  # fmt: skip
        assert main(argv) == 2, argv
        assert capsys.readouterr().err.startswith("relia: "), argv
        assert main([*argv, "--json"]) == 2, argv
        e = json.loads(capsys.readouterr().out)
        assert e["verdict"] == "error" and e["exit_code"] == 2, argv


def _view(tmp_path, *extra):
    return ["check-view", str(tmp_path / "ds"), *extra]


def test_check_view_without_lerobot_is_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", None)
    assert main(_view(tmp_path, "--image", "x.png")) == 2
    assert capsys.readouterr().err.startswith("relia: ")


@pytest.fixture
def fake_lerobot(monkeypatch):
    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = object
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)


def test_check_view_bad_dataset_or_camera_is_exit_2(tmp_path, monkeypatch, fake_lerobot, capsys):
    def no_dataset(cls, args):
        raise SystemExit(f"relia: no LeRobot dataset at {args.root}")

    monkeypatch.setattr(cli, "_open_dataset", no_dataset)
    assert main(_view(tmp_path, "--image", "x.png")) == 2
    assert capsys.readouterr().err.startswith("relia: no LeRobot dataset")

    def two_cameras(ds, camera):
        raise SystemExit("relia: this dataset has 2 cameras; pick one with --camera")

    monkeypatch.setattr(cli, "_open_dataset", lambda cls, args: object())
    monkeypatch.setattr(cli, "_camera_key", two_cameras)
    assert main(_view(tmp_path, "--image", "x.png")) == 2


def test_check_view_missing_image_is_exit_2(tmp_path, monkeypatch, fake_lerobot, capsys):
    import numpy as np

    monkeypatch.setattr(cli, "_open_dataset", lambda cls, args: object())
    monkeypatch.setattr(cli, "_camera_key", lambda ds, camera: "observation.images.wrist")
    frame = np.zeros((4, 4, 3), np.uint8)
    monkeypatch.setattr(cli, "_reference_view", lambda ds, key, eps: (frame, [frame]))
    assert main(_view(tmp_path, "--image", str(tmp_path / "missing.png"))) == 2
    assert capsys.readouterr().err.startswith("relia: ")

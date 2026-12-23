"""Tester: check-demos --stats-only reads meta/info.json and meta/stats.json without lerobot,
and catches a near-zero std (lerobot #5289), a feature without stats (#5719) and broken stats."""

import io
import json
import subprocess
import sys
import urllib.error

import pytest

from relia.checks import dataset_stats
from relia.cli import main

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
          "wrist_roll.pos", "gripper.pos"]  # fmt: skip


def _stat(std, mean=None, lo=None, hi=None):
    n = len(std)
    return {"mean": mean or [0.0] * n, "std": std, "min": lo or [-50.0] * n,
            "max": hi or [50.0] * n, "count": [1000]}  # fmt: skip


def _meta():
    info = {"codebase_version": "v3.0", "features": {
        "action": {"dtype": "float32", "shape": [6], "names": JOINTS},
        "observation.state": {"dtype": "float32", "shape": [6], "names": JOINTS},
        "observation.images.front": {"dtype": "video", "shape": [480, 640, 3]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }}  # fmt: skip
    stats = {
        "action": _stat([10.0] * 6),
        "observation.state": _stat([10.0] * 6),
        "observation.images.front": _stat([[[0.2]], [[0.2]], [[0.2]]]),
        "timestamp": _stat([2.0]),
        "task_index": _stat([0.0]),  # one task: a zero std here is expected, not a trap
    }
    return info, stats


def _write(tmp_path, info, stats):
    meta = tmp_path / "ds" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "stats.json").write_text(json.dumps(stats))
    return str(tmp_path / "ds")


def test_clean_metadata_passes(tmp_path, capsys):
    root = _write(tmp_path, *_meta())
    assert main(["check-demos", root, "--stats-only"]) == 0
    assert "no trap" in capsys.readouterr().out
    assert main(["check-demos", root, "--stats-only", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == "ok" and got["findings"] == []


@pytest.mark.parametrize("std", [1.48e-6, 0.0])
def test_an_idle_joint_is_named_lerobot_5289(tmp_path, capsys, std):
    info, stats = _meta()
    stats["observation.state"]["std"][5] = std
    root = _write(tmp_path, info, stats)
    assert main(["check-demos", root, "--stats-only"]) == 1
    out = capsys.readouterr().out
    assert "observation.state" in out and "gripper.pos" in out and "#5289" in out
    assert main(["check-demos", root, "--stats-only", "--json"]) == 1
    f = json.loads(capsys.readouterr().out)["findings"]
    assert [(x["issue"], x["feature"], x["name"]) for x in f] == [
        ("near_zero_std", "observation.state", "gripper.pos")
    ]


def test_a_feature_without_stats_lerobot_5719(tmp_path, capsys):
    info, stats = _meta()
    info["features"]["observation.force"] = {"dtype": "float32", "shape": [3]}
    root = _write(tmp_path, info, stats)
    assert main(["check-demos", root, "--stats-only", "--json"]) == 1
    f = json.loads(capsys.readouterr().out)["findings"]
    assert [(x["issue"], x["feature"]) for x in f] == [("missing_stats", "observation.force")]


@pytest.mark.parametrize("break_it", ["nan", "inf", "negative_std", "min_above_max"])
def test_broken_stat_values(tmp_path, capsys, break_it):
    info, stats = _meta()
    a = stats["action"]
    if break_it == "nan":
        a["mean"][0] = float("nan")
    elif break_it == "inf":
        a["max"][1] = float("inf")
    elif break_it == "negative_std":
        a["std"][2] = -1.0
    else:
        a["min"][3], a["max"][3] = 10.0, -10.0
    root = _write(tmp_path, info, stats)
    assert main(["check-demos", root, "--stats-only", "--json"]) == 1
    f = json.loads(capsys.readouterr().out)["findings"]
    assert {x["issue"] for x in f} == {"bad_stats"} and f[0]["feature"] == "action"


@pytest.mark.parametrize("json_out", [False, True])
def test_bad_input_exits_2_without_a_traceback(tmp_path, capsys, json_out):
    empty = tmp_path / "empty"
    empty.mkdir()
    junk = tmp_path / "junk" / "meta"
    junk.mkdir(parents=True)
    (junk / "info.json").write_text("{not json")
    (junk / "stats.json").write_text("{}")
    extra = ["--json"] if json_out else []
    for root in (str(empty), str(tmp_path / "junk"), "not a dataset", "../x/y"):
        assert main(["check-demos", root, "--stats-only", *extra]) == 2, root
        out, err = capsys.readouterr()
        assert "Traceback" not in out + err
        if json_out:
            assert json.loads(out)["exit_code"] == 2


def test_a_hub_id_is_fetched_from_the_dataset_repo(monkeypatch, capsys):
    info, stats = _meta()
    stats["action"]["std"][0] = 0.0
    asked = []

    def fake_urlopen(url, timeout):
        asked.append(url)
        if url.endswith("modality.json"):  # a LeRobot dataset has none: not GR00T
            raise urllib.error.HTTPError(url, 404, "Entry not found", None, None)
        return io.BytesIO(json.dumps(info if url.endswith("info.json") else stats).encode())

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", fake_urlopen)
    assert main(["check-demos", "lerobot/svla_so101_pickplace", "--stats-only"]) == 1
    assert asked == [
        "https://huggingface.co/datasets/lerobot/svla_so101_pickplace/resolve/main/meta/modality.json",
        "https://huggingface.co/datasets/lerobot/svla_so101_pickplace/resolve/main/meta/info.json",
        "https://huggingface.co/datasets/lerobot/svla_so101_pickplace/resolve/main/meta/stats.json",
    ]
    assert "shoulder_pan.pos" in capsys.readouterr().out


def test_a_network_error_exits_2(monkeypatch, capsys):
    def down(url, timeout):
        raise OSError("network is unreachable")

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", down)
    assert main(["check-demos", "lerobot/svla_so101_pickplace", "--stats-only", "--json"]) == 2
    assert "unreachable" in json.loads(capsys.readouterr().out)["error"]


def test_compare_is_refused_with_stats_only(tmp_path):
    root = _write(tmp_path, *_meta())
    assert main(["check-demos", root, "--stats-only", "--compare", root]) == 2


def test_stats_only_imports_neither_torch_nor_lerobot(tmp_path):
    root = _write(tmp_path, *_meta())
    code = (
        "import sys; from relia.cli import main; "
        f"rc = main(['check-demos', {root!r}, '--stats-only']); "
        "bad = [m for m in ('torch', 'lerobot') if m in sys.modules]; "
        "sys.exit(0 if rc == 0 and not bad else 1)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_without_lerobot_check_demos_points_to_stats_only(tmp_path, monkeypatch, capsys):
    root = _write(tmp_path, *_meta())
    monkeypatch.setitem(sys.modules, "lerobot", None)
    monkeypatch.setitem(sys.modules, "lerobot.datasets", None)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", None)
    assert main(["check-demos", root]) == 2
    assert "--stats-only" in capsys.readouterr().err


def test_a_v21_dataset_without_stats_json_gets_the_convert_command(monkeypatch, tmp_path, capsys):
    # v2.1 keeps per-episode stats in meta/episodes_stats.jsonl and has no meta/stats.json
    info, _ = _meta()
    info["codebase_version"] = "v2.1"

    def fake_urlopen(url, timeout):
        if url.endswith(("modality.json", "stats.json")):
            raise urllib.error.HTTPError(url, 404, "Entry not found", None, None)
        return io.BytesIO(json.dumps(info).encode())

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", fake_urlopen)
    assert main(["check-demos", "someone/old_set", "--stats-only"]) == 2
    err = capsys.readouterr().err
    assert "v2.1" in err and "no meta/stats.json" in err
    assert "convert_dataset_v21_to_v30 --repo-id=someone/old_set" in err
    assert "--push-to-hub=false" in err  # lerobot's converter pushes by default
    # a local v2.1 folder says the same, not "is this a LeRobot dataset folder?"
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps(info))
    assert main(["check-demos", str(tmp_path), "--stats-only"]) == 2
    err = capsys.readouterr().err
    assert "v2.1" in err and "convert_dataset_v21_to_v30" in err
    assert "is this a LeRobot dataset folder" not in err
    assert f"--root={tmp_path}" in err and "--push-to-hub=false" in err

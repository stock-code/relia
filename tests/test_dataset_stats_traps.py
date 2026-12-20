"""Tester: more metadata traps (quantiles for pi05, names, shapes, cameras, one-frame episodes),
and full check-demos running the metadata audit too."""

import copy
import json
import sys

from test_demos_stats import _meta

from relia.checks import dataset_stats
from relia.cli import main


def _issues(info, stats):
    return [(f["issue"], f["feature"], f["name"]) for f in dataset_stats.audit(info, stats)]


def _with_quantiles(stats, key="action", n=6):
    for q, v in (("q01", -40.0), ("q10", -30.0), ("q50", 0.0), ("q90", 30.0), ("q99", 40.0)):
        stats[key][q] = [v] * n
    return stats


def test_clean_metadata_with_quantiles_has_no_finding():
    info, stats = _meta()
    info["total_episodes"], info["total_frames"] = 10, 3000
    assert _issues(info, _with_quantiles(stats)) == []


def test_non_finite_quantile_is_flagged():
    info, stats = _meta()
    _with_quantiles(stats)["action"]["q99"][2] = float("nan")
    assert ("bad_stats", "action", "q99") in _issues(info, stats)


def test_quantiles_out_of_order_are_flagged():
    info, stats = _meta()
    _with_quantiles(stats)["action"]["q10"][1] = 5.0  # above q50 = 0
    found = _issues(info, stats)
    assert ("bad_quantiles", "action", "shoulder_lift.pos") in found


def test_equal_q01_and_q99_on_a_joint_is_flagged_but_not_on_an_index_column():
    info, stats = _meta()
    _with_quantiles(stats)
    for q in ("q01", "q10", "q50", "q90", "q99"):
        stats["action"][q][4] = 12.0  # wrist_roll's q01 == q99, though its std (10) is not small
    _with_quantiles(stats, "task_index", 1)
    for q in ("q01", "q10", "q50", "q90", "q99"):
        stats["task_index"][q] = [0.0]
    found = _issues(info, stats)
    assert ("flat_quantiles", "action", "wrist_roll.pos") in found
    assert not any(f[1] == "task_index" for f in found)


def test_flat_quantiles_not_repeated_when_the_std_is_already_near_zero():
    info, stats = _meta()
    _with_quantiles(stats)
    stats["action"]["std"][4] = 0.0
    for q in ("q01", "q10", "q50", "q90", "q99"):
        stats["action"][q][4] = 12.0
    found = _issues(info, stats)
    assert ("near_zero_std", "action", "wrist_roll.pos") in found
    assert ("flat_quantiles", "action", "wrist_roll.pos") not in found


def test_names_that_are_a_string_or_the_wrong_length_are_flagged():
    info, stats = _meta()
    info["features"]["action"]["names"] = "shoulder_pan.pos"
    info["features"]["observation.state"]["names"] = ["a", "b"]
    found = _issues(info, stats)
    assert ("bad_names", "action", None) in found
    assert ("bad_names", "observation.state", None) in found


def test_names_as_a_dict_of_lists_or_missing_are_fine():
    info, stats = _meta()
    info["features"]["action"]["names"] = {"motors": [f"m{i}" for i in range(6)]}
    info["features"]["observation.state"]["names"] = None
    assert _issues(info, stats) == []


def test_fewer_frames_than_episodes_is_flagged():
    info, stats = _meta()
    info["total_episodes"], info["total_frames"] = 50, 50
    assert ("one_frame_episodes", None, None) in _issues(info, stats)


def test_stats_of_the_wrong_length_for_the_feature_are_flagged():
    info, stats = _meta()
    for f in ("mean", "std", "min", "max"):
        stats["observation.state"][f] = stats["observation.state"][f][:5]
    assert ("stats_shape_mismatch", "observation.state", "std") in _issues(info, stats)


def test_camera_stats_per_channel_are_not_a_shape_mismatch():
    info, stats = _meta()  # video shape [480, 640, 3], stats [[[x]]] x3
    assert _issues(info, stats) == []


def test_camera_without_stats_is_flagged():
    info, stats = _meta()
    del stats["observation.images.front"]
    assert ("missing_stats", "observation.images.front", None) in _issues(info, stats)


def test_camera_whose_std_is_zero_is_flagged_as_blank():
    info, stats = _meta()
    stats["observation.images.front"]["std"] = [[[0.0]], [[0.0]], [[0.0]]]
    assert ("blank_camera_stats", "observation.images.front", None) in _issues(info, stats)


def test_nothing_numeric_to_check_is_still_clean():
    info, stats = _meta()
    info["features"] = {"observation.images.front": info["features"]["observation.images.front"]}
    stats = {"observation.images.front": stats["observation.images.front"]}
    assert _issues(info, stats) == []


# full check-demos (lerobot stubbed) also runs the audit when the dataset has its metadata files


def _stub_lerobot(monkeypatch, root):
    from test_check_demos_cli import install

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    mod = sys.modules["lerobot.datasets.lerobot_dataset"]
    base = mod.LeRobotDataset

    class WithRoot(base):
        def __init__(self, repo_id, root_=None, **kw):
            super().__init__(repo_id, root_)
            self.root = root

    mod.LeRobotDataset = WithRoot


def _write_meta(path, info, stats):
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text(json.dumps(info))
    (path / "meta" / "stats.json").write_text(json.dumps(stats))


def test_full_check_demos_exits_1_on_a_metadata_trap(monkeypatch, tmp_path, capsys):
    info, stats = _meta()
    stats["action"]["std"][1] = 1e-6
    _write_meta(tmp_path / "ds", info, stats)
    _stub_lerobot(monkeypatch, tmp_path / "ds")
    code = main(["check-demos", "owner/name", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert code == 1 and d["exit_code"] == 1
    assert [f["issue"] for f in d["metadata_findings"]] == ["near_zero_std"]


def test_full_check_demos_prints_the_metadata_line(monkeypatch, tmp_path, capsys):
    info, stats = _meta()
    _write_meta(tmp_path / "ds", info, copy.deepcopy(stats))
    _stub_lerobot(monkeypatch, tmp_path / "ds")
    code = main(["check-demos", "owner/name"])
    out = capsys.readouterr().out
    assert code == 0 and "Metadata: no trap found" in out


def test_full_check_demos_without_metadata_files_says_not_checked(monkeypatch, capsys):
    from test_check_demos_cli import install

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])  # no root, no meta files
    code = main(["check-demos", "owner/name", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert code == 0 and d["metadata_findings"] is None

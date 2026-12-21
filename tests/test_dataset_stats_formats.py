"""Tester: check-demos --stats-only also reads OpenPI norm_stats.json and Isaac-GR00T
meta/stats.json + meta/modality.json, with the same exit codes (0 clean, 1 trap, 2 unreadable)."""

import json

import pytest

from relia.checks import dataset_stats
from relia.cli import main

NAN = float("nan")


def _openpi(**changes):
    st = {"mean": [0.1] * 6, "std": [0.5] * 6, "q01": [-1.0] * 6, "q99": [1.0] * 6}
    norm = {"state": dict(st), "actions": dict(st)}
    for key, fields in changes.items():
        norm[key].update(fields)
    return {"norm_stats": norm}


def _write_openpi(tmp_path, data, as_file=False):
    d = tmp_path / "assets" / "so101"
    d.mkdir(parents=True)
    (d / "norm_stats.json").write_text(json.dumps(data, allow_nan=True))
    return str(d / "norm_stats.json") if as_file else str(d)


MODALITY = {
    "state": {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}},
    "action": {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}},
    "video": {"front": {"original_key": "observation.images.front"}},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def _groot_stats(**changes):
    def st():
        return {"mean": [0.1] * 6, "std": [0.5] * 6, "min": [-1.0] * 6, "max": [1.0] * 6,
                "q01": [-0.9] * 6, "q99": [0.9] * 6}  # fmt: skip

    stats = {"action": st(), "observation.state": st(),
             "timestamp": {"mean": [5.0], "std": [3.0], "min": [0.0], "max": [10.0],
                           "q01": [0.1], "q99": [9.9]}}  # fmt: skip
    for key, fields in changes.items():
        stats[key].update(fields)
    return stats


def _write_groot(tmp_path, stats, modality=MODALITY, meta=True):
    root = tmp_path / "groot_ds"
    d = root / "meta" if meta else root
    d.mkdir(parents=True)
    (d / "stats.json").write_text(json.dumps(stats, allow_nan=True))
    (d / "modality.json").write_text(json.dumps(modality))
    if meta:  # GR00T datasets are LeRobot v2 folders: info.json lists cameras with no stats
        (d / "info.json").write_text(json.dumps({"total_frames": 500, "total_episodes": 5,
            "features": {"observation.images.front": {"dtype": "video", "shape": [480, 640, 3]},
                         "action": {"dtype": "float32", "shape": [6]}}}))  # fmt: skip
    return str(root)


def _run(capsys, root):
    code = main(["check-demos", root, "--stats-only", "--json"])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("as_file", [False, True])
def test_clean_openpi_norm_stats_pass(tmp_path, capsys, as_file):
    root = _write_openpi(tmp_path, _openpi(), as_file=as_file)
    code, got = _run(capsys, root)
    assert code == 0 and got["format"] == "openpi" and got["findings"] == []
    assert main(["check-demos", root, "--stats-only"]) == 0
    assert "openpi" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "issue", "name"),
    [
        ({"actions": {"std": [0.5, 0.5, 0.5, 2e-6, 0.5, 0.5]}}, "near_zero_std", "actions[3]"),
        ({"state": {"std": [0.5, NAN, 0.5, 0.5, 0.5, 0.5]}}, "bad_stats", "std"),
        ({"state": {"std": [0.5, -0.1, 0.5, 0.5, 0.5, 0.5]}}, "bad_stats", "std"),
        ({"actions": {"q01": [-1, -1, -1, -1, -1, 0.3], "q99": [1, 1, 1, 1, 1, 0.3]}},
         "flat_quantiles", "actions[5]"),
        ({"actions": {"q01": [-1, -1, 2, -1, -1, -1]}}, "bad_quantiles", "actions[2]"),
        ({"state": {"mean": [0.1] * 7}}, "stats_shape_mismatch", "mean"),
    ],
)  # fmt: skip
def test_broken_openpi_norm_stats_are_named(tmp_path, capsys, change, issue, name):
    code, got = _run(capsys, _write_openpi(tmp_path, _openpi(**change)))
    assert code == 1 and got["format"] == "openpi"
    assert any(f["issue"] == issue and f["name"] == name for f in got["findings"]), got


def test_openpi_near_zero_std_says_what_inference_does(tmp_path, capsys):
    root = _write_openpi(tmp_path, _openpi(actions={"std": [0.5] * 5 + [0.0]}))
    assert main(["check-demos", root, "--stats-only"]) == 1
    out = capsys.readouterr().out
    assert "actions[5]" in out and "1e-6" in out


def test_openpi_without_mean_or_std_is_flagged(tmp_path, capsys):
    data = _openpi()
    del data["norm_stats"]["state"]["std"]
    code, got = _run(capsys, _write_openpi(tmp_path, data))
    assert code == 1 and got["findings"][0]["issue"] == "missing_stats"


def test_a_norm_stats_file_without_norm_stats_exits_2(tmp_path, capsys):
    root = _write_openpi(tmp_path, {"state": {"mean": [0.0]}}, as_file=True)
    code, got = _run(capsys, root)
    assert code == 2 and "norm_stats" in got["error"]


def test_clean_groot_dataset_passes_without_camera_stats(tmp_path, capsys):
    # GR00T normalizes state and action only: its demo datasets carry no image stats
    code, got = _run(capsys, _write_groot(tmp_path, _groot_stats()))
    assert code == 0 and got["format"] == "groot" and got["findings"] == [], got


def test_groot_stats_json_beside_modality_json_is_read_directly(tmp_path, capsys):
    root = _write_groot(tmp_path, _groot_stats(), meta=False)
    for path in (root, root + "/stats.json"):
        code, got = _run(capsys, path)
        assert code == 0 and got["format"] == "groot"


def test_groot_nan_std_from_merged_stats_is_named_by_slice(tmp_path, capsys):
    # Isaac-GR00T #795: merging stats turns a constant dimension's std into NaN
    stats = _groot_stats(action={"std": [0.5, 0.5, 0.5, 0.5, 0.5, NAN]})
    code, got = _run(capsys, _write_groot(tmp_path, stats))
    assert code == 1
    bad = [f for f in got["findings"] if f["issue"] == "bad_stats"]
    assert bad and bad[0]["feature"] == "action" and "#795" in bad[0]["text"]


def test_groot_near_zero_std_names_the_modality_slice(tmp_path, capsys):
    stats = _groot_stats(**{"observation.state": {"std": [0.5] * 5 + [1e-7]}})
    code, got = _run(capsys, _write_groot(tmp_path, stats))
    assert code == 1
    (f,) = [f for f in got["findings"] if f["issue"] == "near_zero_std"]
    assert f["name"] == "state.gripper[5]"


@pytest.mark.parametrize(
    "gripper", [{"start": 5, "end": 7}, {"start": 5, "end": 5}, {"start": -1, "end": 6},
                {"start": "5", "end": 6}],
)  # fmt: skip
def test_groot_slice_out_of_bounds_is_flagged(tmp_path, capsys, gripper):
    modality = json.loads(json.dumps(MODALITY))
    modality["action"]["gripper"] = gripper
    code, got = _run(capsys, _write_groot(tmp_path, _groot_stats(), modality))
    assert code == 1
    (f,) = [f for f in got["findings"] if f["issue"] == "bad_modality_slice"]
    assert f["feature"] == "action" and f["name"] == "action.gripper"


def test_groot_column_without_stats_is_flagged(tmp_path, capsys):
    stats = _groot_stats()
    del stats["observation.state"]
    code, got = _run(capsys, _write_groot(tmp_path, stats))
    assert code == 1
    assert got["findings"][0]["issue"] == "missing_stats"
    assert got["findings"][0]["feature"] == "observation.state"


def test_groot_original_key_picks_the_column(tmp_path, capsys):
    modality = json.loads(json.dumps(MODALITY))
    modality["state"] = {"arm": {"start": 0, "end": 6, "original_key": "observation.joints"}}
    stats = _groot_stats()
    stats["observation.joints"] = stats.pop("observation.state")
    stats["observation.joints"]["std"] = [0.5, 0.0, 0.5, 0.5, 0.5, 0.5]
    code, got = _run(capsys, _write_groot(tmp_path, stats, modality))
    assert code == 1
    (f,) = [f for f in got["findings"] if f["issue"] == "near_zero_std"]
    assert (f["feature"], f["name"]) == ("observation.joints", "state.arm[1]")


def test_lerobot_json_says_its_format(tmp_path, capsys):
    meta = tmp_path / "ds" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps(
        {"features": {"action": {"dtype": "float32", "shape": [1]}}}))  # fmt: skip
    (meta / "stats.json").write_text(json.dumps(
        {"action": {"mean": [0.0], "std": [1.0], "min": [-1.0], "max": [1.0]}}))  # fmt: skip
    code, got = _run(capsys, str(tmp_path / "ds"))
    assert code == 0 and got["format"] == "lerobot"


def test_a_json_file_of_another_kind_exits_2(tmp_path, capsys):
    f = tmp_path / "other.json"
    f.write_text(json.dumps({"hello": 1}))
    code, got = _run(capsys, str(f))
    assert code == 2 and "norm_stats.json" in got["error"]


def test_audit_path_returns_format_and_findings(tmp_path):
    fmt, found = dataset_stats.audit_path(_write_openpi(tmp_path, _openpi()))
    assert fmt == "openpi" and found == []


def test_openpi_zero_padding_to_model_width_is_not_a_trap(tmp_path, capsys):
    # pi05_droid's published norm_stats.json pads 8 real dims to 32 with all-zero stats: padding
    # is always 0, so (0 - 0) / (0 + 1e-6) is 0, not a blow-up. Only a zero std inside the real
    # width is a trap.
    def padded(std_last=0.4):
        real = {"mean": [0.1] * 7 + [0.45], "std": [0.5] * 7 + [std_last],
                "q01": [-1.0] * 7 + [0.0], "q99": [1.0] * 7 + [0.99]}  # fmt: skip
        return {f: v + [0.0] * 24 for f, v in real.items()}

    root = _write_openpi(tmp_path, {"norm_stats": {"state": padded(), "actions": padded()}})
    code, got = _run(capsys, root)
    assert code == 0 and got["findings"] == [], got
    (tmp_path / "assets").rename(tmp_path / "old")
    root = _write_openpi(tmp_path, {"norm_stats": {"state": padded(0.0), "actions": padded()}})
    code, got = _run(capsys, root)
    assert code == 1 and [f["name"] for f in got["findings"]] == ["state[7]"], got

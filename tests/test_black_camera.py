"""check-demos --stats-only on a camera that recorded only black (#188). The numbers are those of
public datasets, December 2026. In 3,662 cameras of 1,080 of them, the brightest pixel is under 0.1
for three, all black, and 0.62 or more for every other."""

import json

import pytest
from test_demos_stats import _meta

from relia.checks.dataset_stats import audit
from relia.cli import main

CAM = "observation.images.front"
CH = lambda *v: [[[x]] for x in v]  # noqa: E731
LEEAFE = {  # LeeAfe/so101_dataset: 5 episodes, a black picture throughout
    "min": CH(0.0039, 0.0118, 0.0), "max": CH(0.0706, 0.0471, 0.0588),
    "mean": CH(0.0333, 0.0288, 0.0196), "std": CH(0.0065, 0.0034, 0.0056),
    "q10": CH(0.0267, 0.0235, 0.0118), "q90": CH(0.0392, 0.0314, 0.0274),
}  # fmt: skip
TOUCH = {  # zekaiwang/trex_dataset, a touch sensor: dark until something presses it
    "min": CH(0, 0, 0), "max": CH(0.97, 0.9, 0.9), "mean": CH(0.024, 0.02, 0.02),
    "std": CH(0.049, 0.04, 0.04), "q10": CH(0, 0, 0), "q90": CH(0.05, 0.05, 0.05),
}  # fmt: skip


def _with(stats_of_camera, **video):
    info, stats = _meta()
    stats[CAM] = stats_of_camera
    info["features"][CAM]["info"] = video
    return info, stats


def _issues(*a, **k):
    return [f["issue"] for f in audit(*_with(*a, **k))]


def test_a_black_recording_is_called_black_and_not_an_overflow():
    (f,) = audit(*_with(LEEAFE))
    assert (f["issue"], f["feature"], f["value"]) == ("black_camera", CAM, 0.0706)
    assert "black or covered" in f["text"] and "0.071" in f["text"] and "video" in f["text"]
    assert "3697" not in f["text"]


def test_black_wins_over_an_overflowed_std():
    dark = {**LEEAFE, "std": CH(0.0, 0.0, 0.0), "q90": CH(0.06, 0.045, 0.05)}
    assert _issues(dark) == ["black_camera"]


@pytest.mark.parametrize("st", [
    TOUCH,
    {**LEEAFE, "max": CH(0.25, 0.25, 0.25)},  # a dim room
    {**LEEAFE, "max": CH(0.04, 0.04, 0.9)},  # one channel lights up
    {k: v for k, v in LEEAFE.items() if k != "max"},
    {**LEEAFE, "max": []}, {**LEEAFE, "max": None}, {**LEEAFE, "max": "x"},
])  # fmt: skip
def test_a_camera_that_may_have_seen_something_is_not_called_black(st):
    assert "black_camera" not in _issues(st)


def test_a_depth_map_is_not_a_picture():
    assert _issues(LEEAFE, **{"video.is_depth_map": True}) == []  # before lerobot 0.7
    assert _issues(LEEAFE, is_depth_map=True) == []
    info, stats = _with(LEEAFE)
    info["features"][CAM]["video_info"] = {"video.is_depth_map": True}
    assert audit(info, stats) == []
    assert _issues(LEEAFE, **{"video.is_depth_map": False}) == ["black_camera"]


def test_a_zero_std_in_a_lit_picture_is_still_the_overflow():
    # Lellooo/lerobot_dataset
    lit = {"min": CH(0, 0, 0), "max": CH(1, 1, 1), "mean": CH(0.4, 0.4, 0.4),
           "std": CH(0, 0, 0), "q10": CH(0, 0, 0), "q90": CH(0.81, 0.79, 0.76)}  # fmt: skip
    assert _issues(lit) == ["impossible_camera_std"]


@pytest.mark.parametrize("flags", [[], ["--json"], ["--markdown"]])
def test_every_output_says_it(tmp_path, capsys, flags):
    info, stats = _with(LEEAFE)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    (tmp_path / "meta/stats.json").write_text(json.dumps(stats))
    assert main(["check-demos", str(tmp_path), "--stats-only", *flags]) == 1
    assert "black or covered" in capsys.readouterr().out


@pytest.mark.parametrize("lit,want", [(None, 1), (1, 0)])
def test_v21_needs_every_episode_to_be_black(tmp_path, capsys, lit, want):
    dark = {k: v for k, v in LEEAFE.items() if k[0] != "q"} | {"count": [100]}
    bright = {**dark, "max": CH(0.9, 0.9, 0.9)}
    info = {"codebase_version": "v2.1", "total_episodes": 3, "total_frames": 300,
            "features": {CAM: {"dtype": "video", "shape": [480, 640, 3]}}}  # fmt: skip
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    lines = [json.dumps({"episode_index": e, "stats": {CAM: bright if e == lit else dark}})
             for e in range(3)]  # fmt: skip
    (tmp_path / "meta/episodes_stats.jsonl").write_text("\n".join(lines))
    assert main(["check-demos", str(tmp_path), "--stats-only"]) == want
    assert ("black or covered" in capsys.readouterr().out) == bool(want)

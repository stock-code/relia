"""Tester: failure clips on a robot run are kept as the gym runs keep them (every other frame,
downscaled), only for the episodes asked for, under the run folder."""

import numpy as np
import pytest

from relia.sim.clips import Recorder, wanted


def test_which_episodes_get_a_clip():
    assert wanted("failures", ok=False) and not wanted("failures", ok=True)
    assert wanted("all", ok=True) and not wanted("none", ok=False)
    with pytest.raises(ValueError):
        wanted("some", ok=False)


def test_recorder_keeps_every_other_frame_downscaled_to_320_wide():
    rec = Recorder(every=2, max_width=320)
    for t in range(5):
        rec.add(np.full((480, 640, 3), t, np.uint8))
    frames = rec.frames
    assert [int(f[0, 0, 0]) for f in frames] == [0, 2, 4]
    assert frames[0].shape == (240, 320, 3)


def test_saving_writes_under_the_run_folder_and_returns_the_relative_path(tmp_path):
    written = {}

    def write(path, frames, fps):
        written.update(path=path, n=len(frames), fps=fps)

    rec = Recorder(every=2)
    for _ in range(4):
        rec.add(np.zeros((24, 32, 3), np.uint8))
    rel = rec.save(tmp_path / "act", "camera_shift+brightness", 0.5, 7, fps=30, write=write)
    assert rel == "clips/camera_shift+brightness_0.5_7.mp4"
    assert written == {"path": str(tmp_path / "act" / rel), "n": 2, "fps": 15}
    assert (tmp_path / "act" / "clips").is_dir()
    assert Recorder().save(tmp_path, "baseline", 0, 1, fps=30, write=write) is None  # no frames


def test_recorder_copies_frames_so_a_reused_camera_buffer_does_not_overwrite_them():
    buf = np.zeros((24, 32, 3), np.uint8)
    rec = Recorder(every=1)
    for t in range(3):
        buf[:] = t  # a camera that fills the same buffer every step
        rec.add(buf)
    assert [int(f[0, 0, 0]) for f in rec.frames] == [0, 1, 2]


def test_pick_clips_none_reaches_gym_runs_and_their_default_stays_failures(monkeypatch, tmp_path):
    import relia.races.pick
    import relia.sim.run
    from relia.cli import main

    seen = []
    monkeypatch.setattr(relia.sim.run, "load", lambda *a, **k: object())
    monkeypatch.setattr(
        relia.sim.run, "run_cell", lambda *a, **k: seen.append(k.get("clips")) or []
    )

    class R:
        sentence, survivors = "ok", ["a"]

    def fake_pick(runners, seeds, out, **k):
        for run in runners.values():
            run(seeds[:1])
        return R()

    monkeypatch.setattr(relia.races.pick, "pick", fake_pick)
    args = ["pick", "--policy", "x/a", "--policy", "x/b", "--env", "pusht", "--task", "t"]
    assert main([*args, "--out", str(tmp_path / "1"), "--clips", "none"]) == 0
    assert main([*args, "--out", str(tmp_path / "2")]) == 0
    assert seen == ["none", "none", "failures", "failures"]

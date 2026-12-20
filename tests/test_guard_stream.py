"""Tester: relia guard watches the live camera stream while the frame settles (refs #75). A
camera that keeps sending the same picture (frozen) blocks the command and is never saved as
a reference; --min-fps blocks a camera slower than the policy expects. Saved frame files are
not streams, so they are never judged frozen or slow."""

import json
import sys
import types

import numpy as np
import pytest
from test_view_check import scene

from relia.checks.camera import FROZEN_RUN, settled_frame, settled_stream
from relia.cli import main


def _reader(frames, dt):
    """A stub camera: read() gives the next frame and moves a fake clock on by dt seconds."""
    t = [0.0]
    it = iter(frames)

    def read():
        t[0] += dt
        return True, next(it)

    return read, (lambda: t[0])


def _noisy(n, seed=0):
    rng = np.random.default_rng(seed)
    base = scene().astype(np.int16)
    return [np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
            for _ in range(n)]  # fmt: skip


def test_a_live_stream_reports_its_frame_rate_and_no_repeats():
    read, clock = _reader(_noisy(200), 1 / 30)
    frame, stats = settled_stream(read, 1.5, clock=clock)
    assert frame is not None
    assert stats["frames_read"] >= 10
    assert stats["fps"] == pytest.approx(30, rel=0.01)
    assert stats["identical_run"] == 1 and not stats["all_identical"]


def test_a_frozen_stream_is_one_picture_repeated():
    still = scene()
    read, clock = _reader([still.copy() for _ in range(200)], 1 / 30)
    _, stats = settled_stream(read, 1.5, clock=clock)
    assert stats["identical_run"] >= FROZEN_RUN and stats["all_identical"]


def test_a_slow_camera_measures_slow():
    read, clock = _reader(_noisy(200), 1 / 7)
    _, stats = settled_stream(read, 1.5, clock=clock)
    assert stats["fps"] == pytest.approx(7, rel=0.01)


def test_settled_frame_still_returns_just_the_frame():
    read, clock = _reader(_noisy(200), 1 / 30)
    frame = settled_frame(read, 1.5, clock=clock)
    assert isinstance(frame, np.ndarray) and frame.shape == scene().shape


def _fake_camera(monkeypatch, frames, dt):
    """cv2.VideoCapture replaced by a stub that serves `frames` (RGB) as BGR, dt s apart."""
    t = [0.0]
    it = iter(frames)

    class Cap:
        def __init__(self, source):
            pass

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def read(self):
            t[0] += dt
            return True, np.ascontiguousarray(next(it)[..., ::-1])

        def release(self):
            pass

    cv2 = types.SimpleNamespace(VideoCapture=Cap, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr("time.monotonic", lambda: t[0])


def _ref(tmp_path):
    p = tmp_path / "ref.npy"
    np.save(p, scene())
    return str(p)


def _child(tmp_path):
    mark = tmp_path / "ran"
    py = f"import pathlib; pathlib.Path({str(mark)!r}).write_text('x')"
    return mark, ["--", sys.executable, "-c", py]


def test_guard_passes_a_normal_live_stream(tmp_path, monkeypatch, capsys):
    _fake_camera(monkeypatch, _noisy(200), 1 / 30)
    mark, child = _child(tmp_path)
    code = main(["guard", "--ref-image", _ref(tmp_path), "--capture", "0",
                 "--min-fps", "25", *child])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and mark.exists()
    assert "stream: ok" in out and "30.0 fps" in out


def test_guard_blocks_a_frozen_live_stream(tmp_path, monkeypatch, capsys):
    still = scene()
    _fake_camera(monkeypatch, [still.copy() for _ in range(200)], 1 / 30)
    mark, child = _child(tmp_path)
    code = main(["guard", "--ref-image", _ref(tmp_path), "--capture", "0", *child])
    out = capsys.readouterr().out
    assert code == 1 and not mark.exists()
    assert "stream: FAILED" in out and "frozen" in out
    assert "view: ok" in out  # the picture itself matches: only the stream is wrong


def test_guard_blocks_a_camera_below_min_fps_with_json(tmp_path, monkeypatch, capsys):
    _fake_camera(monkeypatch, _noisy(200), 1 / 7)
    code = main(["guard", "--ref-image", _ref(tmp_path), "--capture", "0",
                 "--min-fps", "25", "--json"])  # fmt: skip
    got = json.loads(capsys.readouterr().out)
    assert code == 1 and got["verdict"] == "blocked" and got["failed"] == ["stream"]
    stream = next(c for c in got["checks"] if c["check"] == "stream")
    assert stream["fps"] == pytest.approx(7, rel=0.01)
    assert any("7.0 fps" in line and "--min-fps 25" in line for line in stream["lines"])


def test_without_min_fps_a_slow_camera_is_reported_not_blocked(tmp_path, monkeypatch, capsys):
    _fake_camera(monkeypatch, _noisy(200), 1 / 7)
    assert main(["guard", "--ref-image", _ref(tmp_path), "--capture", "0"]) == 0
    assert "7.0 fps" in capsys.readouterr().out


def test_save_ref_refuses_a_frozen_camera(tmp_path, monkeypatch, capsys):
    still = scene()
    _fake_camera(monkeypatch, [still.copy() for _ in range(200)], 1 / 30)
    snap = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(snap), "--capture", "0"]) == 2
    assert "frozen" in capsys.readouterr().err
    assert not snap.exists()  # nothing written: later sessions would compare with it


def test_save_ref_refuses_a_frozen_named_camera(tmp_path, monkeypatch, capsys):
    still = scene()
    _fake_camera(monkeypatch, [still.copy() for _ in range(400)], 1 / 30)
    snap = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(snap), "--capture", "front=0"]) == 2
    assert "camera front" in capsys.readouterr().err and not snap.exists()


def test_saved_frame_files_are_never_judged_as_streams(tmp_path, capsys):
    ref = _ref(tmp_path)
    snap = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(snap), "--capture", f"front={ref}"]) == 0
    capsys.readouterr()
    code = main(["guard", "--ref", str(snap), "--capture", f"front={ref}", "--min-fps", "25"])
    out = capsys.readouterr().out
    assert code == 0 and "view (front): ok" in out
    assert "stream (front)" in out and "a saved frame" in out


def test_min_fps_needs_a_live_camera(tmp_path, capsys):
    live = tmp_path / "live.npy"
    np.save(live, scene())
    argv = ["guard", "--ref-image", _ref(tmp_path), "--live-image", str(live), "--min-fps", "25"]
    assert main(argv) == 2
    assert "--min-fps" in capsys.readouterr().err
    assert main(["guard", "--ref-image", _ref(tmp_path), "--capture", "0", "--min-fps", "0"]) == 2

"""race-real --robot so101 --demos: check the camera view against training before the arm moves
(stubbed dataset, camera and arm: no lerobot, no hardware)."""

import sys
import types

import numpy as np
import pytest
from test_view_check import smooth_scene

from relia.cli import main
from relia.core import store
from relia.races import real

SCENE = smooth_scene()
TASKS = ["t"]  # the task string the stub training dataset records


def stub(monkeypatch, live, cams=("front",)):
    """A training dataset whose first frames are SCENE, a camera that returns `live`, and a fake
    arm in place of the SO-101."""
    frame = np.moveaxis(SCENE, -1, 0).astype(np.float32) / 255  # CxHxW, 0-1, as LeRobot gives

    class Frame:
        def numpy(self):
            return frame

    class DS:
        def __init__(self, repo_id, root=None):
            feats = {f"observation.images.{c}": {} for c in cams}
            eps = [{"dataset_from_index": i} for i in range(4)]
            tasks = types.SimpleNamespace(index=list(TASKS))
            self.meta = types.SimpleNamespace(
                features=feats, total_episodes=4, episodes=eps, tasks=tasks
            )

        def __getitem__(self, idx):
            return {f"observation.images.{c}": Frame() for c in cams}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = DS
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    grabbed = []

    def grab(source, size=None):
        grabbed.append((source, size))
        return live

    monkeypatch.setattr("relia.checks.camera.grab_frame", grab)
    arm = real.FakeRobot({"x": 0.9, "y": 0.5}, __import__("random").Random(0))
    monkeypatch.setattr("relia.cli._lerobot_robot", lambda args: arm)
    monkeypatch.setattr("relia.checks.preflight.load_config", lambda p: {"type": "act"})
    monkeypatch.setattr(real, "TerminalOperator", lambda *a, **k: real.AutoOperator())
    return grabbed


def args(tmp_path, *extra):
    return ["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(tmp_path / "runs"),
            "--port", "/dev/fake", "--camera", "front=0", "--max", "2", "--device", "cpu",
            "--demos", "owner/data", *extra]  # fmt: skip


def shifted(img, frac):
    return np.roll(img, round(frac * img.shape[1]), axis=1)


def test_an_unmoved_camera_passes_and_the_view_is_recorded(monkeypatch, tmp_path, capsys):
    grabbed = stub(monkeypatch, SCENE)
    assert main(args(tmp_path)) == 0
    assert grabbed == [("0", (640, 480))]
    assert "front vs the first frame of 4 training episodes" in capsys.readouterr().out
    rows = store.read(tmp_path / "runs" / "a")
    view = rows[0].setup["view"]["front"]
    assert abs(view["dx"]) < 0.01 and view["warnings"] == []


def test_a_shifted_camera_stops_the_session_before_the_arm_moves(monkeypatch, tmp_path):
    stub(monkeypatch, shifted(SCENE, 0.1))
    with pytest.raises(SystemExit, match="fix the view"):
        main(args(tmp_path))
    assert not (tmp_path / "runs").exists()


def test_force_runs_anyway_and_records_the_shift(monkeypatch, tmp_path):
    stub(monkeypatch, shifted(SCENE, 0.1))
    assert main(args(tmp_path, "--force")) == 0
    view = store.read(tmp_path / "runs" / "a")[0].setup["view"]["front"]
    assert view["dx"] == pytest.approx(0.1, abs=0.02) and view["warnings"]


def test_a_camera_the_training_data_lacks_is_named(monkeypatch, tmp_path):
    stub(monkeypatch, SCENE, cams=("top",))
    with pytest.raises(SystemExit, match="top"):
        main(args(tmp_path))


def test_demos_is_for_the_real_arm_only(tmp_path):
    a = ["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(tmp_path / "r"),
         "--robot", "fake", "--demos", "owner/data"]  # fmt: skip
    with pytest.raises(SystemExit, match="--robot so101"):
        main(a)


def test_a_resumed_session_with_camera_noise_is_not_a_mixed_setup(monkeypatch, tmp_path, capsys):
    stub(monkeypatch, SCENE)
    main([*args(tmp_path), "--max", "1"])
    stub(monkeypatch, np.clip(SCENE.astype(int) + 3, 0, 255).astype(np.uint8))  # a little brighter
    main(args(tmp_path))  # resume: the view is measured again
    capsys.readouterr()
    main(["compare", str(tmp_path / "runs" / "a"), str(tmp_path / "runs" / "b")])
    assert "mixes setups" not in capsys.readouterr().out


def test_cameras_the_training_data_lacks_are_named_as_not_checked(monkeypatch, tmp_path, capsys):
    stub(monkeypatch, SCENE)
    main([*args(tmp_path), "--camera", "wrist=1"])
    assert "wrist: not in the training dataset, not checked" in capsys.readouterr().out


def test_the_recorded_view_is_plain_floats(monkeypatch, tmp_path):
    stub(monkeypatch, SCENE)
    main(args(tmp_path))
    view = store.read(tmp_path / "runs" / "a")[0].setup["view"]["front"]
    assert all(type(view[k]) is float for k in ("dx", "dy", "degrees", "scale", "light"))


def test_verify_does_not_count_the_measured_view_as_a_setup_change():
    from test_report import ep

    from relia.core.setup import changed_since

    e = ep("a", 1)
    e.setup = {"device": "cpu", "view": {"front": {"dx": 0.01}}}
    assert changed_since([e], {"device": "cpu"}) == []


def test_the_live_grab_asks_for_each_cameras_size(monkeypatch, tmp_path):
    grabbed = stub(monkeypatch, SCENE, cams=("wrist", "scene"))
    main([*args(tmp_path), "--camera", "wrist=0:640x360", "--camera", "scene=1:1920x1080",
          "--force"])  # fmt: skip
    assert ("0", (640, 360)) in grabbed and ("1", (1920, 1080)) in grabbed


def test_grab_frame_sets_the_size_before_reading(monkeypatch):
    calls = []

    class Cap:
        def __init__(self, source):
            calls.append(("open", source))

        def isOpened(self):
            return True

        def set(self, prop, value):
            calls.append(("set", prop, value))
            return True

        def read(self):
            calls.append(("read",))
            return True, np.zeros((360, 640, 3), np.uint8)

        def release(self):
            pass

    cv2 = types.SimpleNamespace(VideoCapture=Cap, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    from relia.checks.camera import grab_frame as _grab_frame

    _grab_frame("0", (640, 360))
    assert calls[1:3] == [("set", 3, 640), ("set", 4, 360)]


def test_a_stretched_frame_is_a_warning_not_a_zoom(capsys):
    Image = pytest.importorskip("PIL.Image")  # resizing needs Pillow, not a core dependency
    from relia.checks.camera import measure_view as _measure_view

    ref = np.ascontiguousarray(SCENE[30:210])  # 320x180: a 16:9 training view
    live = np.asarray(Image.fromarray(ref).resize((320, 240)))  # the same view squeezed into 4:3
    _, warnings = _measure_view("wrist", live, ref, [ref] * 4)
    text = capsys.readouterr().out
    assert any(wn.issue == "aspect" for wn in warnings)
    assert "stretched" in text


def test_a_vla_prompt_unlike_the_training_task_stops_the_session(monkeypatch, tmp_path, capsys):
    stub(monkeypatch, SCENE)
    monkeypatch.setattr("relia.checks.preflight.load_config", lambda p: {"type": "smolvla"})
    with pytest.raises(SystemExit, match="prompt"):
        main([*args(tmp_path), "--instruction", "pick the block"])
    assert "pick the block" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


def test_a_vla_prompt_matching_training_runs(monkeypatch, tmp_path):
    stub(monkeypatch, SCENE)
    monkeypatch.setattr("relia.checks.preflight.load_config", lambda p: {"type": "smolvla"})
    assert main(args(tmp_path)) == 0  # --task t, and the dataset records "t"

"""check-demos and check-view open a folder or a Hub dataset (stubbed: no lerobot, no network)."""

import json
import sys
import types
from typing import ClassVar

import numpy as np
import pytest

from relia.cli import main


class FakeDS:
    opened: ClassVar[list] = []

    def __init__(self, repo_id, root=None, cams=("top",), names=None, frames=None):
        FakeDS.opened.append((repo_id, root))
        rng = np.random.default_rng(0)
        self.n, self.steps = 8, 30
        feats = {f"observation.images.{c}": {} for c in cams}
        feats["action"] = {"names": names}
        eps = [
            {"dataset_from_index": i * self.steps, "dataset_to_index": (i + 1) * self.steps}
            for i in range(self.n)
        ]
        self.meta = types.SimpleNamespace(features=feats, total_episodes=self.n, episodes=eps)
        t = np.linspace(0, 1, self.steps)[:, None]
        acts = [np.hstack([20 * i * t, 10 * t]) for i in range(self.n)]
        acts = [np.vstack([a[:-10], np.repeat(a[-11:-10], 10, 0)]) for a in acts]
        self.hf_dataset = {"action": np.vstack(acts).astype(np.float32)}
        self._frames = frames or [rng.random((3, 16, 16)).astype(np.float32) for _ in range(self.n)]
        self.cams = cams


class Frame:
    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a


def install(monkeypatch, **kw):
    FakeDS.opened = []

    class DS(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, **kw)

        def __getitem__(self, idx):
            e = idx // self.steps
            return {f"observation.images.{c}": Frame(self._frames[e]) for c in self.cams}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = DS
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)


def test_a_local_folder_opens_with_its_repo_id(monkeypatch, tmp_path, capsys):
    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    main(["check-demos", str(tmp_path), "--repo-id", "me/demos"])
    assert FakeDS.opened == [("me/demos", str(tmp_path))]


def test_a_hub_repo_id_opens_from_the_hub(monkeypatch, capsys):
    install(monkeypatch, cams=("front",), names=None)
    main(["check-demos", "owner/name"])
    assert FakeDS.opened == [("owner/name", None)]
    assert "demos" in capsys.readouterr().out


def test_a_name_that_is_neither_folder_nor_hub_id_is_refused_with_exit_2(monkeypatch, capsys):
    install(monkeypatch, cams=("front",))
    assert main(["check-demos", "no_such_folder"]) == 2  # 1 would read as contradictory demos
    err = capsys.readouterr().err
    assert "owner/name" in err and "relia: relia:" not in err


def test_the_only_camera_is_picked_when_none_is_named(monkeypatch, capsys):
    install(monkeypatch, cams=("top",), names={"motors": ["a.pos", "b.pos"]})
    main(["check-demos", "owner/name"])
    assert "camera top" in capsys.readouterr().out


def test_several_cameras_and_no_front_lists_them_with_exit_2(monkeypatch, capsys):
    install(monkeypatch, cams=("top", "wrist"))
    assert main(["check-demos", "owner/name"]) == 2
    err = capsys.readouterr().err
    assert "top" in err and "wrist" in err and "--camera" in err


def test_check_view_names_the_camera_it_picked(monkeypatch, tmp_path, capsys):
    image = pytest.importorskip("PIL.Image")  # check-view's --image needs Pillow (not in core)

    install(monkeypatch, cams=("top",))
    img = tmp_path / "live.png"
    rgb = (np.random.default_rng(1).random((16, 16, 3)) * 255).astype(np.uint8)
    image.fromarray(rgb).save(img)
    main(["check-view", "owner/name", "--image", str(img)])
    out = capsys.readouterr().out
    assert "None" not in out and "top vs the first frame" in out


def test_check_demos_prints_every_joints_share(monkeypatch, capsys):
    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    rc = main(["check-demos", "owner/name"])
    out = capsys.readouterr().out
    assert rc == 0  # unchanged: no contradiction, endings settle
    assert "a.pos" in out and "b.pos" in out and "ending mid-motion" in out


def test_check_demos_compares_two_datasets(monkeypatch, capsys):
    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    rc = main(["check-demos", "owner/before", "--compare", "owner/after"])
    out = capsys.readouterr().out
    assert [r for r, _ in FakeDS.opened] == ["owner/before", "owner/after"]
    assert rc == 0
    assert "owner/before" in out and "owner/after" in out and "-> " in out


def test_check_demos_refuses_to_compare_different_joints(monkeypatch, capsys):
    names = iter([["a.pos", "b.pos"], ["a.pos", "c.pos"]])

    class Two(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=("front",), names=next(names))

        def __getitem__(self, idx):
            return {"observation.images.front": Frame(self._frames[idx // self.steps])}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Two
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--compare", "owner/b"]) == 2
    assert "b.pos" in capsys.readouterr().err


def test_check_demos_refuses_a_comparison_dataset_too_small_to_check(monkeypatch, capsys):
    sizes = iter([8, 2])

    class Small(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=("front",), names=["a.pos", "b.pos"])
            self.n = self.meta.total_episodes = next(sizes)

        def __getitem__(self, idx):
            return {"observation.images.front": Frame(self._frames[idx // self.steps])}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Small
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--compare", "owner/b"]) == 2
    err = capsys.readouterr().err
    assert "owner/b" in err and "at least 3 demos" in err


def test_a_camera_problem_in_the_comparison_dataset_points_at_compare_camera(monkeypatch, capsys):
    cams = iter([("front",), ("top", "wrist")])

    class Cams(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=next(cams), names=["a.pos", "b.pos"])

        def __getitem__(self, idx):
            return {
                f"observation.images.{c}": Frame(self._frames[idx // self.steps]) for c in self.cams
            }

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Cams
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--compare", "owner/b"]) == 2
    err = capsys.readouterr().err
    assert "owner/b" in err and "--compare-camera" in err


def test_check_demos_json_prints_only_json_and_keeps_the_exit_code(monkeypatch, capsys):
    import json

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    rc = main(["check-demos", "owner/name", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert rc == 0 and d["n"] == 8 and "moving_episodes" in d
    assert [j["name"] for j in d["joints"]] == ["a.pos", "b.pos"]


def test_check_demos_json_with_compare_holds_both_and_the_changes(monkeypatch, capsys):
    import json

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    main(["check-demos", "owner/before", "--compare", "owner/after", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["a"]["dataset"] == "owner/before" and d["b"]["dataset"] == "owner/after"
    assert [c["name"] for c in d["changes"]] == ["a.pos", "b.pos", "ending mid-motion"]
    assert {"far_a", "far_b", "points", "interval", "verdict"} <= set(d["changes"][0])
    assert all(round(c["points"], 1) == c["points"] for c in d["changes"])


def test_check_demos_json_refuses_a_dataset_too_small_with_exit_2(monkeypatch, capsys):
    class Small(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=("front",), names=["a.pos", "b.pos"])
            self.n = self.meta.total_episodes = 2

        def __getitem__(self, idx):
            print("a library talking on stdout")  # must not reach the JSON
            return {"observation.images.front": Frame(self._frames[idx // self.steps])}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Small
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--json"]) == 2
    assert "at least 3 demos" in _json_error_of(capsys)


def _json_error_of(capsys) -> str:
    """The --json error contract (skills/relia/SKILL.md): only that JSON on stdout."""
    import json

    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "error" and d["exit_code"] == 2 and d["error"]
    return d["error"]


def test_check_demos_json_bad_path_is_a_json_error_with_exit_2(monkeypatch, capsys):
    install(monkeypatch, cams=("front",))
    assert main(["check-demos", "no_such_folder", "--json"]) == 2
    msg = _json_error_of(capsys)
    assert "owner/name" in msg and not msg.startswith("relia:")


def test_check_demos_json_missing_camera_is_a_json_error_with_exit_2(monkeypatch, capsys):
    install(monkeypatch, cams=("top", "wrist"))
    assert main(["check-demos", "owner/name", "--json"]) == 2
    msg = _json_error_of(capsys)
    assert "top" in msg and "wrist" in msg and "--camera" in msg


def test_check_demos_json_a_dataset_that_fails_to_open_is_exit_2(monkeypatch, capsys):
    class Broken(FakeDS):
        def __init__(self, repo_id, root=None):
            raise FileNotFoundError("meta/info.json")

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Broken
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a"]) == 2
    assert "meta/info.json" in capsys.readouterr().err
    assert main(["check-demos", "owner/a", "--json"]) == 2
    assert "meta/info.json" in _json_error_of(capsys)


def test_check_demos_json_compare_errors_are_json_errors_with_exit_2(monkeypatch, capsys):
    cams = iter([("front",), ("top", "wrist")])

    class Cams(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=next(cams), names=["a.pos", "b.pos"])

        def __getitem__(self, idx):
            return {"observation.images.front": Frame(self._frames[idx // self.steps])}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Cams
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--compare", "owner/b", "--json"]) == 2
    msg = _json_error_of(capsys)
    assert "owner/b" in msg and "--compare-camera" in msg


def test_check_demos_json_keeps_other_stdout_out_of_the_json(monkeypatch, capsys):
    import json

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    import relia.cli

    real = relia.cli._checked_demos

    def chatty(*a, **k):
        print("Resolving data files: 100%")
        return real(*a, **k)

    monkeypatch.setattr(relia.cli, "_checked_demos", chatty)
    main(["check-demos", "owner/name", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["moving_interval"][0] <= d["ends_moving"] <= d["moving_interval"][1]


def test_demo_bounds_are_the_training_datasets_joint_ranges(monkeypatch):
    import argparse

    from relia.cli import _demo_bounds

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    b = _demo_bounds(argparse.Namespace(demos_repo_id="local/dataset"), "owner/name")
    acts = FakeDS("x").hf_dataset["action"]
    assert b == {
        "a.pos": (float(acts[:, 0].min()), float(acts[:, 0].max())),
        "b.pos": (float(acts[:, 1].min()), float(acts[:, 1].max())),
    }


def test_check_demos_compare_says_the_episode_note_once(monkeypatch, capsys):
    from relia.demos import EPISODES_NOTE, Checked, JointCheck

    def flagged(*_):
        jc = JointCheck("a.pos", 0.3, 120.0, (0, 1), (2, 5, 7))
        sentence = f"Contradictory demos: a.pos ... instead. {EPISODES_NOTE}"
        return "observation.images.front", Checked(10, 5, [jc], [jc], 0.0, (30, 30), sentence)

    install(monkeypatch, cams=("front",), names=["a.pos"])
    monkeypatch.setattr("relia.cli._checked_demos", flagged)
    main(["check-demos", "owner/before", "--compare", "owner/after"])
    out = capsys.readouterr().out
    assert out.count(EPISODES_NOTE) == 1 and "owner/after: 10 demos" in out


def _fake_bounds(monkeypatch):
    import relia.cli

    ranges = {"demos/a": {"a.pos": (0.0, 40.0)}, "demos/b": {"a.pos": (0.0, 90.0)}}
    monkeypatch.setattr(relia.cli, "_demo_bounds", lambda args, demos: ranges[demos])
    return ranges


def test_each_side_is_measured_against_its_own_training_demos(monkeypatch):
    import argparse

    from relia.cli import _side_bounds

    ranges = _fake_bounds(monkeypatch)
    args = argparse.Namespace(a="ckpt/a", b="ckpt/b", demos="demos/a", demos_b="demos/b")
    assert _side_bounds(args) == {"ckpt/a": ranges["demos/a"], "ckpt/b": ranges["demos/b"]}


def test_without_demos_b_both_sides_share_the_demos(monkeypatch):
    import argparse

    from relia.cli import _side_bounds

    ranges = _fake_bounds(monkeypatch)
    args = argparse.Namespace(a="ckpt/a", b="ckpt/b", demos="demos/a", demos_b=None)
    assert _side_bounds(args) == {"ckpt/a": ranges["demos/a"], "ckpt/b": ranges["demos/a"]}
    assert _side_bounds(argparse.Namespace(a="x", b="y", demos=None, demos_b=None)) is None


def test_demos_b_needs_demos_and_two_checkpoints():
    import argparse

    from relia.cli import _side_bounds

    with pytest.raises(SystemExit) as e:
        _side_bounds(argparse.Namespace(a="x", b="y", demos=None, demos_b="demos/b"))
    assert "--demos-b needs --demos" in str(e.value)
    with pytest.raises(SystemExit) as e:
        _side_bounds(argparse.Namespace(a="x", b="x", demos="demos/a", demos_b="demos/b"))
    assert "same checkpoint" in str(e.value)


def test_rows_say_which_demos_each_side_was_measured_against(monkeypatch, tmp_path):
    import random

    import relia.cli
    from relia import real, store

    robot = real.FakeRobot({"x": 0.5, "y": 0.5}, random.Random(0))
    monkeypatch.setattr(relia.cli, "_lerobot_robot", lambda args: robot)
    out = tmp_path / "s"
    assert main(["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(out),
                 "--robot", "so101-sim", "--max", "4", "--device", "cpu",
                 "--demos", "demos/a", "--demos-b", "demos/b"]) == 0  # fmt: skip
    rows = store.read(out / "a") + store.read(out / "b")
    assert rows and all(e.setup["envelope_demos"] == {"a": "demos/a", "b": "demos/b"} for e in rows)


def test_demos_b_alone_is_refused_off_the_so101(capsys):
    with pytest.raises(SystemExit) as e:
        main(["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", "o",
              "--robot", "fake", "--demos-b", "owner/name"])  # fmt: skip
    assert "so101" in str(e.value)


def test_check_view_on_another_scene_says_check_the_camera_index(monkeypatch, tmp_path, capsys):
    # Found on the real arm: after the Mac slept, OpenCV index 1 was a room-facing camera, not
    # the wrist camera, and a policy ran two tries on it. check-view must say so, not report
    # a shift or tilt read off an unrelated picture.
    image = pytest.importorskip("PIL.Image")
    from test_view_check import demos_first_frames, scene

    frames = [np.moveaxis(f, -1, 0).astype(np.float32) / 255 for f in demos_first_frames()]
    install(monkeypatch, cams=("wrist",), frames=frames)
    img = tmp_path / "live.png"
    image.fromarray(scene(seed=7)).save(img)
    rc = main(["check-view", "owner/name", "--image", str(img)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "another scene" in out and "index" in out and "moved" not in out


def test_check_view_says_when_training_frames_vary_too_much_for_a_scene_check(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(2)
    noise = [rng.random((3, 120, 160)).astype(np.float32) for _ in range(8)]
    install(monkeypatch, cams=("top",), frames=noise)  # first frames that match nothing
    img = tmp_path / "live.png"
    from PIL import Image

    Image.fromarray((rng.random((120, 160, 3)) * 255).astype(np.uint8)).save(img)
    main(["check-view", "owner/name", "--image", str(img)])
    out = capsys.readouterr().out
    assert "vary too much" in out and "Same scene" not in out


def test_check_demos_without_lerobot_is_exit_2_with_the_install_hint(monkeypatch, capsys):
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", None)  # import fails
    assert main(["check-demos", "owner/a"]) == 2
    assert "--extra sim" in capsys.readouterr().err
    assert main(["check-demos", "owner/a", "--json"]) == 2
    assert "--extra sim" in _json_error_of(capsys)


def test_check_demos_on_a_dataset_without_actions_is_exit_2(monkeypatch, capsys):
    class NoActions(FakeDS):
        def __init__(self, repo_id, root=None):
            super().__init__(repo_id, root, cams=("front",))
            self.hf_dataset = {}

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = NoActions
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    assert main(["check-demos", "owner/a", "--json"]) == 2
    assert "action" in _json_error_of(capsys)


def test_a_bad_path_is_named_once(monkeypatch, capsys):
    install(monkeypatch, cams=("front",))
    assert main(["check-demos", "no_such_folder"]) == 2
    assert capsys.readouterr().err.count("no_such_folder") == 1


def test_a_short_name_that_starts_the_message_is_still_named(monkeypatch, capsys):
    class Small(FakeDS):  # a dataset whose name ("data") starts the error ("dataset ...")
        def __init__(self, repo_id, root=None):
            raise ValueError("dataset has no episodes")

    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = Small
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)
    monkeypatch.chdir(__import__("tempfile").mkdtemp())
    __import__("os").mkdir("data")
    assert main(["check-demos", "data"]) == 2
    assert "relia: data: dataset has no episodes" in capsys.readouterr().err


class CompatibilityError(Exception):  # named as lerobot.datasets.utils names it
    pass


class BackwardCompatibilityError(CompatibilityError):
    pass


OLD_FORMAT = """
The dataset you requested (owner/old) is in 2.1 format.

We introduced a new format since v3.0 which is not backward compatible with v2.1.
Please, update your dataset to the new format using this command:
```
python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=owner/old
```
"""


def _old_format_lerobot(monkeypatch):
    """lerobot 0.4+ refuses a v2.1 dataset with its own exception, not an OSError."""

    install(monkeypatch, cams=("front",))
    mod = sys.modules["lerobot.datasets.lerobot_dataset"]
    ds = mod.LeRobotDataset

    class Old(ds):
        def __init__(self, repo_id, root=None):
            if (root or repo_id).endswith("old"):
                raise BackwardCompatibilityError(OLD_FORMAT)
            super().__init__(repo_id, root)

    mod.LeRobotDataset = Old


def test_check_demos_on_an_old_format_dataset_is_exit_2_with_the_convert_command(
    monkeypatch, capsys
):
    _old_format_lerobot(monkeypatch)
    assert main(["check-demos", "owner/old"]) == 2
    err = capsys.readouterr().err
    assert "2.1" in err and "convert_dataset_v21_to_v30 --repo-id=owner/old" in err
    assert "Discord" not in err and "\n\n" not in err  # one short message, not lerobot's essay
    assert main(["check-demos", "owner/old", "--json"]) == 2
    assert "convert_dataset_v21_to_v30" in _json_error_of(capsys)
    assert main(["check-demos", "owner/new", "--compare", "owner/old", "--json"]) == 2
    assert _json_error_of(capsys).startswith("--compare owner/old")


def _folder(tmp_path, name, version):
    folder = tmp_path / name
    (folder / "meta").mkdir(parents=True)
    (folder / "meta" / "info.json").write_text(json.dumps({"codebase_version": version}))
    return folder


def test_an_old_format_local_folder_gets_the_convert_command_with_its_root(
    monkeypatch, tmp_path, capsys
):
    install(monkeypatch, cams=("front",))
    folder = _folder(tmp_path, "my demos", "v2.1")  # a space: the hint must quote it
    assert main(["check-demos", str(folder), "--repo-id", "me/old", "--json"]) == 2
    msg = _json_error_of(capsys)
    assert "v2.1" in msg and "--repo-id=me/old" in msg and "local/dataset" not in msg
    assert f"--root='{folder}'" in msg and "--push-to-hub=false" in msg
    assert FakeDS.opened == []  # refused before lerobot opens it
    assert main(["check-demos", str(folder), "--json"]) == 2  # no --repo-id given
    assert "--repo-id=<owner/name>" in _json_error_of(capsys)


def test_a_pre_2_1_local_folder_is_exit_2_not_lerobots_not_implemented(
    monkeypatch, tmp_path, capsys
):
    # lerobot raises NotImplementedError, not its CompatibilityError, for v2.0 and older
    install(monkeypatch, cams=("front",))
    folder = _folder(tmp_path, "ancient", "v2.0")
    assert main(["check-demos", str(folder), "--json"]) == 2
    msg = _json_error_of(capsys)
    assert "v2.0" in msg and "v2.1" in msg  # lerobot converts from v2.1 only
    assert main(["check-demos", f"{folder}/", "--json"]) == 2  # a trailing slash: one prefix
    assert _json_error_of(capsys).count("ancient") == 1


def _two_cams(monkeypatch, flag=None):
    """A wrist + scene dataset; `flag` names a camera whose check reads contradictory."""
    import dataclasses

    import relia.demos as demos

    install(monkeypatch, cams=("wrist", "scene"), names=["a.pos", "b.pos"])
    seen = []
    real = demos.check

    def check(ds_demos, names):
        r = real(ds_demos, names)
        cam = ("scene", "wrist")[len(seen) % 2]  # checked in sorted order
        seen.append(cam)
        return dataclasses.replace(r, contradictory=list(r.joints[:1])) if cam == flag else r

    monkeypatch.setattr(demos, "check", check)
    return seen


def test_camera_all_checks_every_camera_in_one_run(monkeypatch, capsys):
    seen = _two_cams(monkeypatch)
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 0
    out = capsys.readouterr().out
    assert seen == ["scene", "wrist"] or sorted(seen) == ["scene", "wrist"]
    assert "camera scene" in out and "camera wrist" in out
    assert len(FakeDS.opened) == 1  # the dataset is opened once


def test_camera_all_exits_1_when_any_camera_flags(monkeypatch, capsys):
    _two_cams(monkeypatch, flag="scene")
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 1


def test_camera_all_json(monkeypatch, capsys):
    _two_cams(monkeypatch, flag="scene")
    assert main(["check-demos", "owner/name", "--camera", "all", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert [c["camera"] for c in out["cameras"]] == [
        "observation.images.scene", "observation.images.wrist"
    ]  # fmt: skip
    assert out["flagged_cameras"] == ["observation.images.scene"] and out["exit_code"] == 1
    assert all("contradictory" in c and "n" in c for c in out["cameras"])


def test_camera_all_with_compare_is_refused(monkeypatch, capsys):
    _two_cams(monkeypatch)
    assert main(["check-demos", "owner/a", "--camera", "all", "--compare", "owner/b"]) == 2
    assert "--compare" in capsys.readouterr().err


def test_camera_all_with_no_camera_is_bad_input(monkeypatch, capsys):
    install(monkeypatch, cams=(), names=["a.pos", "b.pos"])
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 2

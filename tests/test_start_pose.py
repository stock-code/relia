"""race-real --robot so101 --demos: the arm's pose at connect against the training demos' first
frames, before the policy moves it (issue #185). Stubbed arm and dataset: no lerobot, no
hardware."""

import argparse
import sys
import types

import numpy as np
import pytest

from relia.robot.lerobot_robot import LerobotRobot
from relia.sim.so101_sim import JOINTS

LIMITS = {j: (-10.0, 10.0) for j in JOINTS}


class Arm:
    def __init__(self, pose):
        self.pose, self.disconnected = pose, False

    def get_observation(self):
        return dict(self.pose)

    def disconnect(self):
        self.disconnected = True


def driver(force=False):
    return LerobotRobot(object(), ["a"], "t", start_limits=LIMITS, force=force)


def test_an_arm_inside_the_demos_start_range_goes_on(capsys):
    arm, d = Arm(dict.fromkeys(JOINTS, 0.0)), driver()
    d._after_connect(arm)
    assert d._robot is arm and not arm.disconnected
    assert "start pose" not in capsys.readouterr().out


def test_an_arm_far_from_the_demos_start_stops_and_lets_go_without_moving(capsys):
    arm, d = Arm(dict.fromkeys(JOINTS, 0.0) | {"shoulder_lift.pos": -90.0}), driver()
    with pytest.raises(SystemExit, match="pass --force"):
        d._after_connect(arm)
    assert arm.disconnected and d._robot is None
    out = capsys.readouterr().out
    assert "shoulder_lift.pos is at -90, 80 past where the demos start (-10 to 10)" in out


def test_force_warns_and_goes_on(capsys):
    arm, d = Arm(dict.fromkeys(JOINTS, 0.0) | {"shoulder_lift.pos": -90.0}), driver(force=True)
    d._after_connect(arm)
    assert d._robot is arm and not arm.disconnected
    assert "shoulder_lift.pos is at -90" in capsys.readouterr().out


def test_demo_starts_are_the_first_frame_of_each_episode(monkeypatch):
    from relia.cli import _demo_starts

    class DS:
        def __init__(self, repo_id, root=None):
            eps = [{"dataset_from_index": i * 3} for i in range(2)]
            feats = {"observation.state": {"names": ["a.pos", "gripper.pos"]}}
            self.meta = types.SimpleNamespace(features=feats, total_episodes=2, episodes=eps)
            state = [[-5, 1], [50, 50], [50, 50], [5, 9], [60, 60], [60, 60]]
            self.hf_dataset = {"observation.state": np.array(state, dtype=np.float32)}

    _install(monkeypatch, DS)
    got = _demo_starts(argparse.Namespace(demos_repo_id="x"), "owner/data")
    assert got == {"a.pos": (-5.0, 5.0), "gripper.pos": (1.0, 9.0)}


def test_demos_without_a_state_skip_the_check(monkeypatch, capsys):
    from relia.cli import _demo_starts

    class DS:
        def __init__(self, repo_id, root=None):
            self.meta = types.SimpleNamespace(features={}, total_episodes=0, episodes=[])
            self.hf_dataset = {}

    _install(monkeypatch, DS)
    assert _demo_starts(argparse.Namespace(demos_repo_id="x"), "owner/data") is None
    assert "start pose is not checked" in capsys.readouterr().out


def test_race_real_hands_the_start_range_and_force_to_the_arm(monkeypatch):
    import relia.cli
    import relia.robot.lerobot_robot

    made = {}
    monkeypatch.setattr(relia.robot.lerobot_robot, "LerobotRobot", lambda *a, **k: made.update(k))
    monkeypatch.setattr(relia.cli, "_robot_checks", lambda *a, **k: True)
    monkeypatch.setattr(relia.cli, "_side_bounds", lambda args: None)
    monkeypatch.setattr(relia.cli, "_demo_starts", lambda args, demos: {demos: (0.0, 1.0)})
    for name, attr in (("lerobot.cameras.opencv", "OpenCVCameraConfig"),
                       ("lerobot.robots.so_follower", "SO101FollowerConfig")):  # fmt: skip
        mod = types.ModuleType(name)
        setattr(mod, attr, lambda *a, **k: None)
        monkeypatch.setitem(sys.modules, name, mod)
    for name in ("lerobot", "lerobot.cameras", "lerobot.robots"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    args = argparse.Namespace(
        robot="so101", port="/dev/x", a="ckpt/a", b="ckpt/b", camera=["wrist=0"], force=True,
        robot_id="r", fps=30, max_s=20.0, device="cpu", instruction="", task="t",
        demos="demos/a", demos_b=None,
    )  # fmt: skip
    relia.cli._lerobot_robot(args)
    assert made["start_limits"] == {"demos/a": (0.0, 1.0)} and made["force"] is True


def _install(monkeypatch, DS):
    mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    mod.LeRobotDataset = DS
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", mod)


def test_a_failed_reading_still_lets_the_arm_go(monkeypatch):
    class Dead(Arm):
        def get_observation(self):
            raise ConnectionError("motor 5 timed out")

    arm, d = Dead({}), driver()
    with pytest.raises(ConnectionError):
        d._after_connect(arm)
    d.disconnect()
    assert arm.disconnected


def test_limits_named_unlike_the_arm_say_the_start_was_not_checked(capsys):
    arm = Arm(dict.fromkeys(JOINTS, 0.0))
    d = LerobotRobot(object(), ["a"], "t", start_limits={"joint_0": (-1.0, 1.0)})
    d._after_connect(arm)
    assert d._robot is arm
    assert "start pose is not checked" in capsys.readouterr().out


def test_demos_b_alone_with_a_state_still_gives_a_range(monkeypatch):
    import relia.cli

    starts = {"demos/a": None, "demos/b": {"a.pos": (0.0, 1.0)}}
    monkeypatch.setattr(relia.cli, "_demo_starts", lambda args, demos: starts[demos])
    a = argparse.Namespace(demos="demos/a", demos_b="demos/b")
    assert relia.cli._start_limits(a) == {"a.pos": (0.0, 1.0)}

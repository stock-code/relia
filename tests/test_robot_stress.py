"""Stress axes on a robot with lerobot's interface (the simulated SO-101), with a fake robot."""

import numpy as np
import pytest

from relia.races import real
from relia.sim.perturb import AXES, StressedRobot

PLACE = {"x_mm": 100.0, "y_mm": 120.0, "yaw_deg": 15.0}


class FakeBot:
    robot_type = "so101_follower"

    def __init__(self):
        self.sent, self.placed = [], None

    def start_episode(self, seed=None, placement=None):
        self.sent, self.placed = [], dict(placement)

    def get_observation(self):
        return {"shoulder_pan.pos": 1.0, "front": np.full((20, 40, 3), 200, np.uint8)}

    def send_action(self, action):
        self.sent.append(dict(action))
        return action

    @property
    def episode_ended(self):
        return False


def episode(axis, severity, placement=PLACE, steps=5):
    bot = StressedRobot(FakeBot(), axis, severity)
    bot.start_episode(seed=7, placement=placement)
    frames = [bot.get_observation()["front"]]
    for t in range(steps):
        bot.send_action({"shoulder_pan.pos": float(t), "gripper.pos": 50.0})
    return bot, frames


@pytest.mark.parametrize("axis", [*AXES, "baseline"])
def test_severity_zero_changes_nothing(axis):
    bot, frames = episode(axis, 0.0)
    assert (frames[0] == 200).all() and bot.robot.placed == PLACE
    assert [a["shoulder_pan.pos"] for a in bot.robot.sent] == [0, 1, 2, 3, 4]
    assert bot.params == {}


def test_camera_axes_change_images_not_joints():
    bot = StressedRobot(FakeBot(), "brightness", 1.0)
    bot.start_episode(placement=PLACE)
    obs = bot.get_observation()
    assert obs["front"].max() == 80 and obs["shoulder_pan.pos"] == 1.0


def test_latency_holds_the_first_command_then_lags_three_steps_at_30_fps():
    bot, _ = episode("latency", 1.0)
    assert bot.params == {"steps": 3}
    assert [a["shoulder_pan.pos"] for a in bot.robot.sent] == [0, 0, 0, 0, 1]


def test_action_noise_is_in_degrees_and_the_same_for_every_policy_on_a_placement():
    a, _ = episode("action_noise", 1.0)
    b, _ = episode("action_noise", 1.0)
    c, _ = episode("action_noise", 1.0, placement={**PLACE, "x_mm": 140.0})
    noise = [s["shoulder_pan.pos"] - t for t, s in enumerate(a.robot.sent)]
    assert 0 < np.std(noise) < 10 and a.robot.sent == b.robot.sent != c.robot.sent


def test_object_shift_moves_the_box_up_to_5_cm_and_records_it():
    bot, _ = episode("object_shift", 1.0)
    dx = bot.robot.placed["x_mm"] - PLACE["x_mm"]
    dy = bot.robot.placed["y_mm"] - PLACE["y_mm"]
    assert 0 < np.hypot(dx, dy) <= 50 and bot.robot.placed["yaw_deg"] == 15.0
    assert bot.params == {"dx_cm": round(dx / 10, 2), "dy_cm": round(dy / 10, 2)}


def test_rows_record_the_cell_and_what_was_drawn():
    pair = real.Pair(0, PLACE, "ab")
    run = real.RobotRun(steps=10, truth=True)
    row = real._row("a", "p", "pick", pair, run, True, "sim", 0, axis="latency", severity=1.0,
                    stress={"steps": 3})  # fmt: skip
    assert row.cell == ("latency", 1.0) and row.params["stress"] == {"steps": 3}
    assert row.params["placement"] == PLACE
    plain = real._row("a", "p", "pick", pair, run, True, "sim", 0)
    assert plain.cell == ("baseline", 0.0) and "stress" not in plain.params


def test_latency_follows_the_robots_own_frame_rate():
    slow = FakeBot()
    slow.fps = 15
    bot = StressedRobot(slow, "latency", 1.0)
    bot.start_episode(placement=PLACE)
    assert bot.params == {"steps": 2}  # 100 ms at 15 fps


def test_two_pairs_on_the_same_placement_draw_different_stress():
    def draw(index, by_pair=True):
        bot = StressedRobot(FakeBot(), "occlusion", 1.0, by_pair=by_pair)
        bot.start_episode(placement=PLACE, index=index)
        return bot.params

    assert draw(0) == draw(0) and draw(0) != draw(1)
    assert draw(0, by_pair=False) == draw(1, by_pair=False)  # rows made before: placement only


def test_send_action_returns_what_the_robot_sent():
    class Clipping(FakeBot):
        def send_action(self, action):
            super().send_action(action)
            return {k: min(v, 2.0) for k, v in action.items()}

    bot = StressedRobot(Clipping(), "baseline", 0.0)
    bot.start_episode(placement=PLACE)
    assert bot.send_action({"shoulder_pan.pos": 5.0}) == {"shoulder_pan.pos": 2.0}

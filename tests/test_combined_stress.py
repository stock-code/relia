"""Tester: several stress axes at once (`--axis brightness+camera_shift`), the way a real bench
drifts, with one shared severity and the same per-pair seeding as a single axis."""

import numpy as np
import pytest
from test_robot_stress import PLACE, FakeBot

from relia.core.axes import axis_name, parse_axes
from relia.sim.perturb import StressedRobot


def test_specs_parse_to_known_axes_in_one_fixed_order():
    assert parse_axes("brightness") == ("brightness",)
    assert parse_axes("baseline") == ()
    assert parse_axes("camera_shift+brightness") == ("brightness", "camera_shift")
    assert axis_name("camera_shift+brightness") == "brightness+camera_shift"
    assert axis_name("brightness") == "brightness" and axis_name("baseline") == "baseline"


@pytest.mark.parametrize(
    "spec", ["sunlight", "brightness+brightness", "baseline+brightness", "brightness+", ""]
)
def test_bad_specs_are_refused(spec):
    with pytest.raises(ValueError):
        parse_axes(spec)


def episode(axis, severity, index=3):
    bot = StressedRobot(FakeBot(), axis, severity)
    bot.start_episode(seed=7, placement=PLACE, index=index)
    frame = bot.get_observation()["front"]
    for t in range(5):
        bot.send_action({"shoulder_pan.pos": float(t), "gripper.pos": 50.0})
    return bot, frame


def test_light_and_camera_together_darken_and_shift_the_same_frame():
    bot, frame = episode("brightness+camera_shift", 1.0)
    dx = bot.params["camera_shift"]["dx"]
    assert bot.params["brightness"] == {"factor": 0.4} and abs(dx) == 0.12
    edge = slice(0, 5) if dx > 0 else slice(-5, None)  # 12% of 40 columns, zero-filled
    assert (frame[:, edge] == 0).all() and frame.max() == 80


def test_image_and_motor_axes_together_change_both_and_reproduce():
    bot, frame = episode("brightness+action_noise", 1.0)
    again, frame2 = episode("brightness+action_noise", 1.0)
    sent = [a["shoulder_pan.pos"] for a in bot.robot.sent]
    assert frame.max() == 80 and sent != [0, 1, 2, 3, 4]
    assert np.array_equal(frame, frame2) and again.robot.sent == bot.robot.sent


def test_moved_box_and_latency_together():
    bot, _ = episode("latency+object_shift", 1.0)
    assert bot.robot.placed != PLACE and set(bot.params["object_shift"]) == {"dx_cm", "dy_cm"}
    assert [a["shoulder_pan.pos"] for a in bot.robot.sent] == [0, 0, 0, 0, 1]


def test_a_combined_axis_at_severity_zero_changes_nothing():
    bot, frame = episode("brightness+camera_shift+latency", 0.0)
    assert (frame == 200).all() and bot.params == {}
    assert [a["shoulder_pan.pos"] for a in bot.robot.sent] == [0, 1, 2, 3, 4]


def test_the_order_a_combination_is_written_in_does_not_change_the_draw():
    a, fa = episode("camera_shift+brightness", 1.0)
    b, fb = episode("brightness+camera_shift", 1.0)
    assert a.params == b.params and np.array_equal(fa, fb)
    assert a.axis == "brightness+camera_shift"


def test_the_cli_takes_a_combined_axis_and_stores_it_under_one_name(monkeypatch):
    import relia.cli
    from relia.cli import main

    seen = {}

    def stop(args, names):
        seen["axis"] = args.axis
        raise SystemExit(0)

    monkeypatch.setattr(relia.cli, "_so101_sim_runners", stop)
    args = ["pick", "--policy", "x/a", "--policy", "x/b", "--env", "so101-sim", "--task", "t",
            "--out", "unused"]  # fmt: skip
    with pytest.raises(SystemExit) as e:
        main([*args, "--axis", "camera_shift+brightness"])
    assert e.value.code == 0 and seen["axis"] == "brightness+camera_shift"
    with pytest.raises(SystemExit) as e:
        main([*args, "--axis", "sunlight+brightness"])
    assert e.value.code == 2


def test_axis_description_and_label_join_the_parts():
    from relia.core.axes import AXES, axis_description, axis_label

    assert axis_description("camera_shift+brightness") == (
        f"{AXES['brightness'].what} + {AXES['camera_shift'].what}"
    )
    assert axis_description("latency") == AXES["latency"].what
    assert axis_description("old_custom_axis") == ""  # unknown names in old rows don't crash
    assert axis_label("brightness+camera_shift") == "brightness + camera shift"
    assert axis_label("camera_zoom") == "camera zoom"

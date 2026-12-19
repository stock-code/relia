"""Commands outside the joint range the training demos covered (issue #143): measured, never
clamped. Pure numpy, no torch."""

import numpy as np
import pytest

from relia.core.envelope import bounds, excursions, sentence

NAMES = ["shoulder_pan.pos", "elbow_flex.pos", "gripper.pos"]


def demos():
    return np.array([[-30.0, 10.0, 0.0], [40.0, 80.0, 100.0], [0.0, 45.0, 50.0]])


def test_bounds_are_each_joints_training_range():
    assert bounds(demos(), NAMES) == {
        "shoulder_pan.pos": (-30.0, 40.0),
        "elbow_flex.pos": (10.0, 80.0),
        "gripper.pos": (0.0, 100.0),
    }


def test_commands_within_the_margin_are_not_reported():
    b = bounds(demos(), NAMES)
    sent = [{"shoulder_pan.pos": 44.9, "elbow_flex.pos": 6.0, "gripper.pos": 100.0}] * 10
    assert excursions(sent, b) == {}


def test_a_joint_past_the_margin_is_reported_with_its_size_and_steps():
    b = bounds(demos(), NAMES)
    sent = [{"shoulder_pan.pos": 0.0, "elbow_flex.pos": 45.0}] * 8 + [
        {"shoulder_pan.pos": 49.6, "elbow_flex.pos": 45.0},
        {"shoulder_pan.pos": 46.0, "elbow_flex.pos": 45.0},
    ]
    assert excursions(sent, b) == {"shoulder_pan.pos": {"past": 9.6, "steps": 2, "of": 10}}
    assert "shoulder_pan.pos" in sentence(excursions(sent, b)) and "9.6" in sentence(
        excursions(sent, b)
    )


def test_the_gripper_and_joints_without_bounds_are_left_out():
    b = bounds(demos(), NAMES)
    sent = [{"gripper.pos": 300.0, "wrist_roll.pos": 500.0, "elbow_flex.pos": 45.0}]
    assert excursions(sent, b) == {}
    assert excursions([], b) == {}
    assert sentence({}) == ""


def test_bounds_need_one_name_per_column():
    with pytest.raises(ValueError, match="3 columns"):
        bounds(demos(), NAMES[:2])


def test_a_row_records_the_envelope_only_when_something_left_it():
    from relia.races.real import Pair, RobotRun, _row

    pair = Pair(0, {"x_mm": 100.0}, "ab")
    quiet = _row("a", "p", "t", pair, RobotRun(steps=5), True, "op", 0)
    assert "envelope" not in quiet.params
    out = {"shoulder_pan.pos": {"past": 9.6, "steps": 2, "of": 10}}
    loud = _row("a", "p", "t", pair, RobotRun(steps=5, envelope=out), True, "op", 0)
    assert loud.params["envelope"] == out


def test_demos_with_no_actions_are_refused():
    with pytest.raises(ValueError, match="no actions"):
        bounds(np.zeros((0, 3)), NAMES)


def test_a_nan_command_counts_as_out_of_range():
    b = bounds(demos(), NAMES)
    found = excursions([{"shoulder_pan.pos": float("nan"), "elbow_flex.pos": 45.0}], b)
    assert found == {"shoulder_pan.pos": {"past": float("inf"), "steps": 1, "of": 1}}


def test_the_sentence_says_the_units_are_the_demos():
    found = {"shoulder_pan.pos": {"past": 9.6, "steps": 2, "of": 10}}
    assert "the demos' units" in sentence(found)


# ---- the arm's start pose against the demos' first frames (issue #185)

START_NAMES = ["shoulder_lift.pos", "elbow_flex.pos", "gripper.pos"]


def starts():
    return np.array([[-15.0, 90.0, 2.0], [-5.0, 95.0, 10.0], [-10.0, 92.0, 5.0]])


def test_start_bounds_are_the_range_of_the_demos_first_frames():
    from relia.core.envelope import start_bounds

    assert start_bounds(starts(), START_NAMES) == {
        "shoulder_lift.pos": (-15.0, -5.0),
        "elbow_flex.pos": (90.0, 95.0),
        "gripper.pos": (2.0, 10.0),
    }


def test_a_start_within_the_margin_is_not_flagged():
    from relia.core.envelope import check_start_pose, start_bounds

    lim = start_bounds(starts(), START_NAMES)
    now = {"shoulder_lift.pos": -29.0, "elbow_flex.pos": 109.0, "gripper.pos": 29.0}
    assert check_start_pose(now, lim) == []


def test_a_joint_far_outside_the_demos_start_range_is_named_with_its_angle_and_range():
    from relia.core.envelope import check_start_pose, start_bounds

    lim = start_bounds(starts(), START_NAMES)
    now = {"shoulder_lift.pos": -90.0, "elbow_flex.pos": 92.0, "gripper.pos": 5.0}
    (w,) = check_start_pose(now, lim)
    assert w == ("shoulder_lift.pos is at -90, 75 past where the demos start (-15 to -5)")


def test_the_gripper_has_its_own_margin():
    from relia.core.envelope import check_start_pose, start_bounds

    lim = start_bounds(starts(), START_NAMES)
    near = {"shoulder_lift.pos": -10.0, "elbow_flex.pos": 92.0, "gripper.pos": 29.0}
    far = near | {"gripper.pos": 31.0}
    assert check_start_pose(near, lim, margin=1.0) == []  # 19 past: inside the gripper's 20
    assert check_start_pose(far, lim, margin=100.0)[0].startswith("gripper.pos is at 31")


def test_joints_the_arm_does_not_report_or_nan_readings():
    from relia.core.envelope import check_start_pose, start_bounds

    lim = start_bounds(starts(), START_NAMES)
    now = {"shoulder_lift.pos": float("nan"), "gripper.pos": 5.0}
    (w,) = check_start_pose(now, lim)
    assert w.startswith("shoulder_lift.pos is at nan")

"""check-pose: each joint alone, slowly, against the simulator's picture (no simulator here)."""

from relia.sim import pose
from relia.sim.so101_sim import JOINTS


class Arm:
    """Follows commands; `stuck` stops a joint at a value."""

    def __init__(self, stuck=None):
        self.q = {j: (-40.0 if j != "gripper.pos" else 5.0) for j in JOINTS}  # folded at rest
        self.stuck, self.sent = stuck or {}, []

    def get_observation(self):
        return dict(self.q)

    def send_action(self, a):
        self.sent.append(dict(a))
        for j, v in a.items():
            self.q[j] = min(v, self.stuck[j]) if j in self.stuck else v
        return a


def run(arm, replies):
    it = iter(replies)
    said = []
    res = pose.check(arm, pose.poses(), lambda p, i: f"{i}.png", lambda q: next(it), said.append,
                     seconds=0.1, fps=10, sleep=lambda s: None)  # fmt: skip
    return res, said


def test_each_joint_turns_alone_from_the_middle_and_back():
    steps = pose.poses(20)
    assert [p.name for p in steps[:3]] == ["middle", "shoulder_pan", "middle"]
    assert len(steps) == 1 + 2 * len(JOINTS)
    for p in steps[1::2]:
        changed = [j for j in JOINTS if p.goal[j] != pose.MIDDLE[j]]
        assert changed == [f"{p.name}.pos"]


def test_no_step_moves_a_joint_more_than_the_cap():
    arm = Arm()
    pose.move(arm, pose.MIDDLE, seconds=0.1, fps=10, cap=3.0, sleep=lambda s: None)
    prev = {j: -40.0 if j != "gripper.pos" else 5.0 for j in JOINTS}
    for a in arm.sent:
        assert all(abs(a[j] - prev[j]) <= 3.0 + 1e-9 for j in JOINTS)
        prev = a
    assert arm.q == pose.MIDDLE


def test_a_matching_arm_passes():
    res, _ = run(Arm(), ["y"] * 7)
    ok, lines = pose.verdict(res)
    assert ok and lines == []


def test_a_joint_the_operator_says_went_the_wrong_way_fails_by_name():
    res, _ = run(Arm(), ["y", "y", "n", "y", "y", "y", "y"])
    ok, lines = pose.verdict(res)
    assert not ok and lines[0].startswith("shoulder_lift: did not match the picture")


def test_a_joint_that_stops_short_of_its_goal_fails_by_name():
    res, _ = run(Arm(stuck={"elbow_flex.pos": 8.0}), ["y"] * 7)
    ok, lines = pose.verdict(res)
    assert not ok and lines == ["elbow_flex: elbow_flex.pos stopped -12.0 from its goal "
                                "(blocked, at a limit, or not holding torque)."]  # fmt: skip


def test_quitting_stops_moving_and_says_it_did_not_finish():
    arm = Arm()
    res, _ = run(arm, ["y", "q"])
    ok, lines = pose.verdict(res)
    assert len(res) == 2 and not ok and "stopped after 2 of 7 checks" in lines[-1]


def test_it_ends_back_where_the_arm_started_even_after_quitting():
    # lerobot turns the follower's torque off on disconnect: from a raised pose the arm drops
    for replies in (["y"] * 7, ["y", "q"]):
        arm = Arm()
        start = dict(arm.q)
        run(arm, replies)
        assert arm.q == start


def test_it_goes_back_even_when_the_operator_interrupts():
    arm = Arm()
    start = dict(arm.q)

    def ctrl_c(_q):
        raise KeyboardInterrupt

    try:
        pose.check(arm, pose.poses(), lambda p, i: "", ctrl_c, lambda s: None, 0.1, 10,
                   sleep=lambda s: None)  # fmt: skip
    except KeyboardInterrupt:
        pass
    assert arm.q == start


def test_the_first_move_from_rest_is_slow_before_any_direction_is_known():
    arm = Arm()  # folded: 40 degrees from the middle on most joints
    pose.move(arm, pose.MIDDLE, seconds=0.1, fps=10, sleep=lambda s: None, speed=pose.SLOW)
    assert len(arm.sent) >= 40 / pose.SLOW * 10  # 4 s at 10 steps a second, plus the hold


def test_a_gripper_a_few_points_short_still_passes_a_joint_does_not():
    class Short(Arm):  # reads 6 short of every command on one joint
        def __init__(self, joint):
            super().__init__()
            self.joint = joint

        def get_observation(self):
            return {**self.q, self.joint: self.q[self.joint] - 6.0}

    assert pose.verdict(run(Short("gripper.pos"), ["y"] * 7)[0])[0]
    assert not pose.verdict(run(Short("wrist_flex.pos"), ["y"] * 7)[0])[0]


def test_a_failure_moving_back_does_not_hide_the_first_error():
    class Dead(Arm):  # the bus dies after the arm has started moving
        def send_action(self, a):
            if len(self.sent) >= 20:  # well past AT_REST, so parking must move
                raise ConnectionError("bus gone")
            return super().send_action(a)

    said = []
    try:
        pose.check(Dead(), pose.poses(), lambda p, i: "", lambda q: "y", said.append, 0.1, 10,
                   sleep=lambda s: None)  # fmt: skip
    except ConnectionError as exc:
        assert str(exc) == "bus gone"
    assert "Could not move the arm back" in said[-1]

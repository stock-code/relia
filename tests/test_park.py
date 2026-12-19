"""lerobot turns the follower's torque off on disconnect: the arm must be back at rest first,
or it drops from wherever the last episode left it (holding the box up, at the end of a pick)."""

from relia.robot.lerobot_robot import LerobotRobot
from relia.sim import pose
from relia.sim.so101_sim import JOINTS

REST = {j: (-90.0 if j != "gripper.pos" else 2.0) for j in JOINTS}
UP = {j: (10.0 if j != "gripper.pos" else 30.0) for j in JOINTS}  # mid-lift


class Arm:
    def __init__(self):
        self.q, self.at_disconnect = dict(REST), None

    def get_observation(self):
        return dict(self.q)

    def send_action(self, a):
        self.q.update(a)
        return a

    def disconnect(self):
        self.at_disconnect = dict(self.q)


def test_race_real_puts_the_arm_back_at_rest_before_letting_go():
    arm = Arm()
    bot = LerobotRobot(arm, ["p"], "pick", realtime=False)
    bot._robot, bot._rest, bot._sleep = arm, dict(REST), lambda s: None
    arm.q = dict(UP)  # where the last episode ended
    bot.disconnect()
    assert arm.at_disconnect == REST


def test_parking_lets_go_of_the_box_before_moving_the_arm():
    arm = Arm()
    arm.q = dict(UP)  # box held: gripper at 30
    sent = []
    arm.send_action = lambda a: sent.append(dict(a)) or arm.q.update(a)
    pose.park(arm, REST, print, sleep=lambda s: None)
    opened = next(i for i, a in enumerate(sent) if a["gripper.pos"] >= pose.OPEN)
    assert all(a["shoulder_lift.pos"] == UP["shoulder_lift.pos"] for a in sent[: opened + 1])
    assert arm.q == REST


def test_parking_goes_slowly_and_a_failure_still_lets_go():
    arm = Arm()
    arm.q = dict(UP)
    sent = []
    arm.send_action = lambda a: sent.append(a) or arm.q.update(a)
    pose.park(arm, REST, print, sleep=lambda s: None)
    assert arm.q == REST and len(sent) >= 100 / pose.SLOW * 30  # 100 degrees at 10/s, 30 fps

    def dead(_a):
        raise ConnectionError("bus gone")

    said = []
    arm.q = dict(UP)
    arm.send_action = dead
    pose.park(arm, REST, said.append, sleep=lambda s: None)  # no raise: disconnect still runs
    assert "Could not move the arm back" in said[-1]


class Logged:
    """Records the order of place, run, mark and reset across a session."""

    def __init__(self, redo=()):
        self.name, self.log, self.redo = "pat", [], set(redo)

    def place(self, pair, policy):
        self.log.append(("place", pair.index))

    def mark(self, pair, policy, run):
        self.log.append(("mark", pair.index))
        if (pair.index, policy) in self.redo:
            self.redo.discard((pair.index, policy))
            return "redo"
        return "success"


def _each_episode_is_followed_by_a_reset(log):
    for i, step in enumerate(log):
        if step[0] == "mark":
            assert log[i + 1][0] == "reset", log
        if step[0] == "place" and i > 0:
            assert log[i - 1][0] == "reset", log


def test_race_real_parks_the_arm_after_every_episode_including_a_redo():
    import random

    from relia.races.real import FakeRobot, Workspace, race_real, schedule

    op = Logged(redo={(0, "new")})
    robot = FakeRobot({"a": 0.5, "b": 0.5}, random.Random(0))
    robot.reset = lambda: op.log.append(("reset",))
    race_real(robot, op, ("a", "b"), ("old", "new"), "pick", schedule(3, 4, Workspace()), None)
    _each_episode_is_followed_by_a_reset(op.log)
    marks = sum(s[0] == "mark" for s in op.log)
    assert op.log.count(("reset",)) == marks == 9  # 4 pairs x 2, plus the redo


def test_a_robot_without_reset_runs_as_before():
    import random

    from relia.races.real import AutoOperator, FakeRobot, Workspace, race_real, schedule

    robot = FakeRobot({"a": 0.5, "b": 0.5}, random.Random(0))
    _, a, b = race_real(robot, AutoOperator(), ("a", "b"), ("old", "new"), "pick",
                        schedule(3, 4, Workspace()), None)  # fmt: skip
    assert len(a) == len(b) == 4


def test_replay_scripted_parks_the_arm_after_every_episode_including_a_redo():
    from relia.races.real import RobotRun, Workspace, schedule
    from relia.sim.scripted import replay

    op = Logged(redo={(1, "scripted")})

    class Runner:
        def run(self, policy, pair):
            return RobotRun(steps=1)

        def reset(self):
            op.log.append(("reset",))

    replay(Runner(), op, "pick", schedule(2000, 3, Workspace()), None)
    _each_episode_is_followed_by_a_reset(op.log)
    assert op.log.count(("reset",)) == 4  # 3 placements + 1 redo


def test_the_real_arm_parks_between_episodes_and_sims_do_not():
    from relia.sim.scripted import Replay

    arm = Arm()
    arm.q = dict(UP)
    bot = LerobotRobot(arm, ["p"], "pick", realtime=False)
    bot._robot, bot._rest, bot._sleep = arm, dict(REST), lambda s: None
    bot.reset()
    assert arm.q == REST

    arm.q = dict(UP)
    Replay(sim=None, robot=arm, rest=dict(REST), sleep=lambda s: None).reset()
    assert arm.q == REST

    arm.q = dict(UP)
    Replay(sim=None).reset()  # simulator only: nothing to park
    LerobotRobot(arm, ["p"], "pick", realtime=False).reset()  # no rest recorded: not a real arm
    assert arm.q == UP


def test_parking_an_arm_already_at_rest_sends_nothing():
    arm = Arm()
    sent, said = [], []
    arm.send_action = lambda a: sent.append(a) or arm.q.update(a)
    pose.park(arm, {**REST, "wrist_flex.pos": REST["wrist_flex.pos"] + 1.5}, said.append,
              sleep=lambda s: None)  # fmt: skip
    assert sent == [] and said == []


SAG = {**REST, "shoulder_lift.pos": REST["shoulder_lift.pos"] + 3.5,
       "elbow_flex.pos": REST["elbow_flex.pos"] - 3.4}  # fmt: skip


def test_a_real_arm_sagging_under_gravity_counts_as_parked():
    """Real Feetech servos settle 3.3-3.4 degrees off rest under gravity on shoulder_lift and
    elbow_flex: that arm is parked, and a second gripper cycle on exit is wrong."""
    arm = Arm()
    arm.q = dict(SAG)
    sent = []
    arm.send_action = lambda a: sent.append(dict(a)) or arm.q.update(a)
    pose.park(arm, REST, print, sleep=lambda s: None)
    assert sent == []


def test_an_arm_well_away_from_rest_still_parks():
    arm = Arm()
    arm.q = {**REST, "shoulder_lift.pos": REST["shoulder_lift.pos"] + 10.0}
    pose.park(arm, REST, print, sleep=lambda s: None)
    assert arm.q == REST

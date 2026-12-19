"""Real-simulator checks (slow, need the `sim` extra). Run with: RELIA_SIM_TESTS=1 pytest -k sim"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RELIA_SIM_TESTS") != "1", reason="set RELIA_SIM_TESTS=1 to run simulator tests"
)

POLICY = "lerobot/act_aloha_sim_transfer_cube_human"
TASK = "AlohaTransferCube-v0"


def test_sim_same_seeds_give_identical_rows(tmp_path):
    from relia.sim.run import load, run_cell

    m = load(POLICY, "aloha", TASK)
    runs = [
        run_cell(m, "brightness", 1.0, [1000, 1001], tmp_path / str(i), "t", batch=2, clips="none")
        for i in range(2)
    ]
    key = [[(e.seed, e.success, e.steps, e.rewards) for e in r] for r in runs]
    assert key[0] == key[1]


def test_sim_severity_zero_matches_baseline(tmp_path):
    from relia.sim.run import load, run_cell

    m = load(POLICY, "aloha", TASK)
    base = run_cell(m, "baseline", 0.0, [1000, 1001], tmp_path, "t", batch=2, clips="none")
    zero = run_cell(m, "latency", 0.0, [1000, 1001], tmp_path, "t", batch=2, clips="none")
    assert [(e.success, e.rewards) for e in base] == [(e.success, e.rewards) for e in zero]


def test_sim_the_robot_driver_reproduces_lerobots_rollout(tmp_path):
    # relia race-real drives robots through lerobot's Robot interface; on lerobot's SimRobot the
    # same seeds must give the same outcomes as relia's rollout-based runner.
    from lerobot.envs.configs import AlohaEnvConfig
    from lerobot.robots.sim_robot import SimRobotConfig

    from relia.races.real import Pair
    from relia.robot.lerobot_robot import LerobotRobot
    from relia.sim.run import load, run_cell

    seeds = [1000, 1001, 1002]
    m = load(POLICY, "aloha", TASK)
    rows = run_cell(m, "baseline", 0.0, seeds, tmp_path, "t", batch=1, clips="none")
    robot = LerobotRobot(
        SimRobotConfig(env=AlohaEnvConfig(task=TASK)), [POLICY], task="", realtime=False,
        seed=seeds[0],
    )  # fmt: skip
    try:
        runs = [robot.run(POLICY, Pair(i, {}, "ab")) for i in range(len(seeds))]
    finally:
        robot.disconnect()
    assert [r.truth for r in runs] == [e.success for e in rows]
    assert all(abs(r.steps - e.steps) <= 1 for r, e in zip(runs, rows, strict=True))


def test_sim_the_driver_seeds_the_policy_before_each_episode(monkeypatch):
    # a sampling policy (diffusion) reproduces only if its noise is seeded per pair, before reset
    import lerobot.common.control_utils as cu
    import lerobot.policies.utils as pu
    import lerobot.utils.feature_utils as fu
    import lerobot.utils.random_utils as ru

    from relia.races.real import Pair, policy_seed
    from relia.robot.lerobot_robot import LerobotRobot, Loaded

    calls = []
    monkeypatch.setattr(ru, "set_seed", lambda s: calls.append(("seed", s)))
    monkeypatch.setattr(cu, "predict_action", lambda *a, **k: None)
    monkeypatch.setattr(pu, "make_robot_action", lambda *a, **k: {})
    monkeypatch.setattr(fu, "build_dataset_frame", lambda *a, **k: {})

    class Stub:
        config = type("C", (), {"device": "cpu"})()

        def reset(self):
            calls.append(("reset",))

    class Bot:
        robot_type, episode_ended = "so101_follower", True
        latest = type("L", (), {"is_success": [True]})()

        def start_episode(self, seed=None, placement=None):
            calls.append(("start",))

        def get_observation(self):
            return {}

        def send_action(self, action):
            return action

    bot = LerobotRobot(Bot(), ["p"], "pick", realtime=False)
    bot._robot, bot._loaded["p"] = bot.robot_cfg, Loaded(Stub(), Stub(), Stub())
    pair = Pair(2, {"x_mm": 110.0}, "ab")
    bot.run("p", pair)
    assert calls[:3] == [("start",), ("seed", policy_seed(pair)), ("reset",)]


def test_sim_the_driver_measures_commands_outside_the_demos_without_changing_them(monkeypatch):
    """--demos: each command sent is checked against the training range, and sent unchanged."""
    import lerobot.common.control_utils as cu
    import lerobot.policies.utils as pu
    import lerobot.utils.feature_utils as fu
    import lerobot.utils.random_utils as ru

    from relia.races.real import Pair
    from relia.robot.lerobot_robot import LerobotRobot, Loaded

    plan = iter([10.0, 52.0, 20.0] * 2)
    monkeypatch.setattr(ru, "set_seed", lambda s: None)
    monkeypatch.setattr(cu, "predict_action", lambda *a, **k: None)
    monkeypatch.setattr(pu, "make_robot_action", lambda *a, **k: {"shoulder_pan.pos": next(plan)})
    monkeypatch.setattr(fu, "build_dataset_frame", lambda *a, **k: {})

    class Stub:
        config = type("C", (), {"device": "cpu"})()

        def reset(self):
            pass

    class Bot:
        robot_type = "so101_follower"
        latest = type("L", (), {"is_success": [False]})()

        def __init__(self):
            self.sent = []

        @property
        def episode_ended(self):
            return len(self.sent) == 3

        def start_episode(self, seed=None, placement=None):
            pass

        def get_observation(self):
            return {}

        def send_action(self, action):
            self.sent.append(dict(action))
            return action

    # each policy against its own training demos: q's demos reached 60, so 52 is inside them
    bounds = {"p": {"shoulder_pan.pos": (0.0, 40.0)}, "q": {"shoulder_pan.pos": (0.0, 60.0)}}
    bot = LerobotRobot(Bot(), ["p", "q"], "pick", realtime=False, bounds=bounds)
    bot._robot = bot.robot_cfg
    bot._loaded["p"] = bot._loaded["q"] = Loaded(Stub(), Stub(), Stub())
    run = bot.run("p", Pair(0, {"x_mm": 110.0}, "ab"))
    assert [a["shoulder_pan.pos"] for a in bot._robot.sent] == [10.0, 52.0, 20.0]  # unchanged
    assert run.envelope == {"shoulder_pan.pos": {"past": 12.0, "steps": 1, "of": 3}}
    bot._robot.sent = []
    assert bot.run("q", Pair(0, {"x_mm": 110.0}, "ab")).envelope == {}


def test_sim_check_pose_rehearses_on_the_simulated_arm(tmp_path):
    from relia.cli import main

    assert (
        main(["check-pose", "--robot", "so101-sim", "--out", str(tmp_path), "--seconds", "0.5"])
        == 0
    )
    assert len(list(tmp_path.glob("*.png"))) == 13
    assert '"ok": true' in (tmp_path / "check-pose.json").read_text()


def test_sim_the_so101_follower_builds_without_a_missing_driver():
    # the arm's own install: building the follower imports its motor bus (nothing connects)
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower import SO101FollowerConfig

    make_robot_from_config(SO101FollowerConfig(port="/dev/null", id="follower"))


def _so101_like(order):
    from types import SimpleNamespace

    # a real arm's features in a given joint order, plus a reading rollout drops
    return SimpleNamespace(
        observation_features={**{k: float for k in order}, "temp": float, "wrist": (480, 640, 3)},
        action_features={k: float for k in order},
    )


def test_sim_the_driver_feeds_joints_in_the_checkpoints_order_as_rollout_does():
    """lerobot-rollout reorders the arm's joints to the checkpoint's and drops non-joint
    readings; the driver must build the same frame and command layout."""
    from relia.robot.lerobot_robot import match_rollout

    class Policy:
        config = type("C", (), {"action_feature_names": ["shoulder.pos", "elbow.pos"]})()

    pre = type("P", (), {"steps": []})()
    f = match_rollout(_so101_like(["elbow.pos", "shoulder.pos"]), Policy(), pre, sim=False)
    assert f["action"]["names"] == ["shoulder.pos", "elbow.pos"]
    assert f["observation.state"]["names"] == ["shoulder.pos", "elbow.pos"]
    assert "observation.images.wrist" in f
    Policy.config.action_feature_names = None  # no saved order: the arm's own order, as rollout
    f = match_rollout(_so101_like(["elbow.pos", "shoulder.pos"]), Policy(), pre, sim=False)
    assert f["action"]["names"] == ["elbow.pos", "shoulder.pos"]


def test_sim_the_driver_holds_a_relative_action_anchor_as_rollout_does():
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

    from relia.robot.lerobot_robot import match_rollout

    class Policy:
        config = type("C", (), {"action_feature_names": None})()

        def count_queued_actions(self):
            return 0

    step = RelativeActionsProcessorStep(enabled=True)
    pre = type("P", (), {"steps": [step]})()
    policy = Policy()
    match_rollout(_so101_like(["shoulder.pos"]), policy, pre, sim=False)
    assert step._count_queued_actions == policy.count_queued_actions


def test_sim_a_wrist_only_arm_still_records_its_clip(monkeypatch):
    import lerobot.common.control_utils as cu
    import lerobot.policies.utils as pu
    import lerobot.utils.feature_utils as fu
    import lerobot.utils.random_utils as ru
    import numpy as np

    from relia.races.real import Pair
    from relia.robot.lerobot_robot import LerobotRobot, Loaded

    monkeypatch.setattr(ru, "set_seed", lambda s: None)
    monkeypatch.setattr(cu, "predict_action", lambda *a, **k: None)
    monkeypatch.setattr(pu, "make_robot_action", lambda *a, **k: {})
    monkeypatch.setattr(fu, "build_dataset_frame", lambda *a, **k: {})

    class Stub:
        config = type("C", (), {"device": "cpu"})()

        def reset(self):
            pass

    class Bot:
        robot_type, latest = "so101_follower", type("L", (), {"is_success": [False]})()
        steps = 0

        @property
        def episode_ended(self):
            return self.steps == 4

        def start_episode(self, seed=None, placement=None):
            pass

        def get_observation(self):
            self.steps += 1
            return {"shoulder.pos": 0.0, "wrist": np.zeros((48, 64, 3), np.uint8)}

        def send_action(self, action):
            return action

    bot = LerobotRobot(Bot(), ["p"], "pick", realtime=False, keep_frames=True)
    bot._robot, bot._loaded["p"] = bot.robot_cfg, Loaded(Stub(), Stub(), Stub())
    run = bot.run("p", Pair(0, {}, "ab"))
    assert len(run.recorder.frames) == 2  # every 2nd of 4 steps, from the only camera

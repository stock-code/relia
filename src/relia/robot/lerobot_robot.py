"""Drive any lerobot robot with a policy, one episode at a time, for `relia race-real`.

The same code runs a real arm (`so101_follower`, ...) and lerobot's `SimRobot`, which puts a
simulator behind the robot interface. On a sim robot the simulator reports success, so a
session can run unattended and be checked against `relia race`; on a real robot the person
marks it. Needs the `sim` extra (torch, lerobot); imported only when a robot is used.

The control loop follows lerobot's own pieces (policy loading as in lerobot-rollout, then
`predict_action` and `make_robot_action` each tick) so observations and actions are processed
the way lerobot processes them."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from relia.races.real import Pair, RobotRun, policy_seed


@dataclass
class Loaded:
    policy: object
    pre: object
    post: object
    features: dict | None = None  # frame and command layout for this checkpoint (`match_rollout`)


def match_rollout(robot, policy, pre, sim: bool) -> dict:
    """Set up a checkpoint on a robot the way `lerobot-rollout` does, with lerobot's own helpers:
    a real robot keeps only its joint readings (`.pos`, `.vel`) and cameras; joints follow the
    checkpoint's saved order (`action_feature_names`), and a state that is a permutation of the
    commands is refused; a relative-action preprocessor holds its anchor while a chunk drains.
    Returns the features `build_dataset_frame` and `make_robot_action` use."""
    from lerobot.processor.relative_action_processor import bind_relative_anchor
    from lerobot.rollout.context import (
        _align_to_checkpoint_order,
        _assert_state_matches_action_order,
    )
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import hw_to_dataset_features

    def joint(k, v):
        return isinstance(v, tuple) or (v is float and (sim or k.endswith((".pos", ".vel"))))

    names = getattr(policy.config, "action_feature_names", None)
    order = list(names) if names else None
    obs = {k: v for k, v in robot.observation_features.items() if joint(k, v)}
    act = {k: v for k, v in robot.action_features.items() if sim or k.endswith((".pos", ".vel"))}
    obs = _align_to_checkpoint_order(obs, order, what="state")
    act = _align_to_checkpoint_order(act, order, what="action")
    features = {**hw_to_dataset_features(act, ACTION), **hw_to_dataset_features(obs, OBS_STR)}
    _assert_state_matches_action_order(features, list(act))
    bind_relative_anchor(policy, pre)
    return features


def clip_camera(obs: dict) -> str | None:
    """The camera a clip shows: `front` if there is one, else the first image (a wrist-only
    arm has no `front`)."""
    if "front" in obs:
        return "front"
    return next((k for k, v in obs.items() if getattr(v, "ndim", 0) == 3), None)


@dataclass
class LerobotRobot:
    """`robot_cfg` is a lerobot RobotConfig, or a ready robot object (relia's SO101Sim);
    `policies` lists the checkpoints (Hub id or local dir). `max_s` caps an episode on a real
    robot; a sim robot also stops when its episode ends."""

    robot_cfg: object
    policies: list[str]
    task: str
    fps: int = 30
    max_s: float = 30.0
    device: str = "auto"
    realtime: bool = True  # sleep to hold fps; off for sim robots run unattended
    seed: int | None = None  # sim only: both episodes of pair i reset with seed + i
    keep_frames: bool = False  # keep a camera (as the policy saw it) for a clip: `clip_camera`
    # per policy, the joint ranges of its training demos: measure commands past them
    bounds: dict[str, dict] | None = None
    # a real arm: joint ranges of the demos' first frames; a start far outside them stops the
    # session before the policy moves the arm, unless `force` (race-real --force)
    start_limits: dict[str, tuple[float, float]] | None = None
    force: bool = False
    _robot: object = None
    _rest: dict | None = None  # a real arm's joints at connect: parked there before letting go
    _sleep: object = time.sleep
    _loaded: dict[str, Loaded] = field(default_factory=dict)
    _features: dict = field(default_factory=dict)

    def connect(self) -> None:
        import torch  # noqa: F401  (fail early, before the arm moves, if the extra is missing)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.robots import make_robot_from_config
        from lerobot.robots.sim_robot import SimRobot

        from relia.core.setup import pick_device
        from relia.robot.migrate import ensure_current

        device = pick_device(self.device)
        # a lerobot RobotConfig, or a ready robot object (relia's simulated SO-101)
        is_cfg = not hasattr(self.robot_cfg, "get_observation")
        robot = make_robot_from_config(self.robot_cfg) if is_cfg else self.robot_cfg
        for name in self.policies:
            path = ensure_current(name)  # old Hub checkpoints converted to lerobot 0.7's format
            pcfg = PreTrainedConfig.from_pretrained(path)
            pcfg.pretrained_path = path
            pcfg.device = device
            policy = get_policy_class(pcfg.type).from_pretrained(path, config=pcfg)
            policy = policy.to(device)
            policy.eval()
            pre, post = make_pre_post_processors(
                policy_cfg=pcfg, pretrained_path=path,
                preprocessor_overrides={"device_processor": {"device": device}},
            )  # fmt: skip
            if isinstance(robot, SimRobot):  # the env's processors around the policy's, as in eval
                env_pre, env_post = make_env_pre_post_processors(robot.config.env, pcfg)
                pre.steps = [*env_pre.steps, *pre.steps]
                post.steps = [*post.steps, *env_post.steps]
            sim = isinstance(robot, SimRobot) or hasattr(robot, "episode_ended")
            self._loaded[name] = Loaded(policy, pre, post, match_rollout(robot, policy, pre, sim))
        robot.connect()
        if is_cfg and not isinstance(robot, SimRobot):
            self._after_connect(robot)
        else:
            self._robot = robot

    def _after_connect(self, robot) -> None:
        """A real arm: its joints now are where it parks between episodes; with `start_limits`,
        they are checked against where the training demos start before anything moves."""
        from relia.core.envelope import check_start_pose
        from relia.sim.pose import reading

        self._robot = robot  # set first: a failed reading still lets the arm go on disconnect
        rest = reading(robot)
        limits = self.start_limits or {}
        if limits and not set(limits) & set(rest):
            print(f"The demos' joint names {sorted(limits)} are not the arm's {sorted(rest)}, "
                  "so the arm's start pose is not checked")  # fmt: skip
        off = check_start_pose(rest, limits) if limits else []
        if off:
            print("The arm's start pose is outside the training demos' start poses:")
            for line in off:
                print(f"  {line}")
            print("  (the arm returns to this pose after every episode; degrees, gripper 0-100)")
            if not self.force:
                robot.disconnect()  # nothing has moved yet: no park needed
                self._robot = None
                raise SystemExit(
                    "relia: move the arm to where the demos start before the session, "
                    "or pass --force"
                )
        self._rest = rest

    def reset(self) -> None:
        """Between episodes, a real arm goes back to rest (`pose.park`); a simulator has no
        recorded rest and starts each episode afresh."""
        if self._robot is not None and self._rest is not None:
            from relia.sim.pose import park

            park(self._robot, self._rest, print, self.fps, self._sleep)

    def disconnect(self) -> None:
        if self._robot is not None:
            if self._rest is not None:
                from relia.sim.pose import park

                park(self._robot, self._rest, print, self.fps, self._sleep)
            self._robot.disconnect()
            self._robot = None

    def run(self, policy: str, pair: Pair) -> RobotRun:
        import torch
        from lerobot.common.control_utils import predict_action
        from lerobot.policies.utils import make_robot_action
        from lerobot.robots.sim_robot import SimRobot
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame
        from lerobot.utils.random_utils import set_seed

        if self._robot is None:
            self.connect()
        robot, m = self._robot, self._loaded[policy]
        sim = hasattr(robot, "episode_ended")  # lerobot's SimRobot or relia's SO101Sim
        if sim:
            seed = None if self.seed is None else self.seed + pair.index
            if isinstance(robot, SimRobot):
                robot.start_episode(seed=seed)
            else:  # relia's sims also take the placement, so sim and real share the schedule
                kw = {"index": pair.index} if getattr(robot, "takes_index", False) else {}
                robot.start_episode(seed=seed, placement=pair.placement, **kw)
        set_seed(policy_seed(pair))  # a diffusion policy's noise, the same on a rerun
        m.policy.reset()
        m.pre.reset()
        m.post.reset()
        device = torch.device(m.policy.config.device)
        from relia.sim.clips import Recorder

        rec = Recorder() if self.keep_frames else None
        t0 = time.perf_counter()
        steps = 0
        limits = (self.bounds or {}).get(policy)
        sent: list[dict[str, float]] = []  # only with bounds; the commands themselves go as is
        while time.perf_counter() - t0 < self.max_s or sim:
            tick = time.perf_counter()
            obs = robot.get_observation()
            if rec is not None and (cam := clip_camera(obs)) is not None:
                rec.add(obs[cam])
            features = m.features if m.features is not None else self._features
            frame = build_dataset_frame(features, obs, prefix=OBS_STR)
            action = predict_action(
                frame, m.policy, device, m.pre, m.post, use_amp=False, task=self.task,
                robot_type=robot.robot_type,
            )  # fmt: skip
            command = make_robot_action(action, features)
            if limits is not None:
                sent.append({k: float(v) for k, v in command.items() if k in limits})
            robot.send_action(command)
            steps += 1
            if sim and robot.episode_ended:
                break
            if self.realtime:
                time.sleep(max(0.0, 1 / self.fps - (time.perf_counter() - tick)))
        truth = bool(robot.latest.is_success[0]) if sim else None
        rewards, hold, moved = robot.trace() if hasattr(robot, "trace") else ([], None, None)
        from relia.core.envelope import excursions, sentence

        envelope = excursions(sent, limits) if limits else {}
        if envelope:
            print(f"  pair {pair.index}, {policy}: {sentence(envelope)}")
        return RobotRun(
            steps=steps, wall_s=time.perf_counter() - t0, truth=truth,
            env="sim" if sim else "real", rewards=rewards, contact_hold=hold, moved_mm=moved,
            recorder=rec, envelope=envelope,
        )  # fmt: skip

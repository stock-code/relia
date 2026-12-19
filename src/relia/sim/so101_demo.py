"""Scripted top-down picks on the simulated SO-101, to make demonstrations a policy can learn from.

The scripted pick knows where the box is (a policy never does): move above it, open, descend,
close, lift. Each waypoint is solved by damped least-squares inverse kinematics on the gripper
frame (jaw tips pointing down, jaws across the box), and the arm moves between waypoints in
joint space, with IK waypoints on the way down so the descent is straight. Its actions use the
real follower's names and units (degrees, gripper 0 to 100), so recorded episodes look like
teleoperated SO-101 data."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from relia.sim.so101_sim import JOINTS, SO101Sim

# gripper.pos is 0..100; 60 opens the jaws about 87 mm. The fixed jaw sits 20 mm behind the
# gripper frame along the closing axis and the open moving jaw about 64 mm ahead, so a box
# centred 22 mm ahead has about 22 mm of clearance on each side (IK and sag errors are 5-10 mm).
OPEN, CLOSED = 60.0, 0.0
CENTER = 0.022
HOLD = 30  # steps holding the lifted box after the plan
ROLL_SLACK_M = 0.005  # a face within 5 mm of the best IK error counts as reachable
DESCENT = 4  # IK waypoints on the way down to the grasp
PENETRATION_M = 0.002  # a graze shallower than this doesn't stop the arm


def target_rotation(theta: float) -> np.ndarray:
    """Gripper frame pointing down (its x axis to -z), jaws closing across a box turned theta."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([math.cos(theta), math.sin(theta), 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def ik(
    sim: SO101Sim, pos, theta: float, q0: np.ndarray, iters: int = 200
) -> tuple[np.ndarray, float]:
    """Arm joints (5, radians) putting the gripper frame at `pos`, jaws closing along theta,
    leaning toward pointing down; and the remaining error (position m + closing-axis angle)."""
    mj = sim._mj
    m = sim.model
    d = mj.MjData(m)
    d.qpos[:] = sim.data.qpos
    d.qpos[:5] = q0[:5]
    sid = m.site("gripperframe").id
    want_r = target_rotation(theta)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
    for _ in range(iters):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err_p = np.asarray(pos) - d.site_xpos[sid]
        r = d.site_xmat[sid].reshape(3, 3)
        # the arm has 5 joints: hold the jaws' closing axis across the box face (2 constraints)
        # and only lean the approach axis toward straight down (the wrist can't always reach it)
        zc, xc = r[:, 2], r[:, 0]
        zw = want_r[:, 2]
        err_r = np.cross(zc, zw) + 0.15 * np.cross(xc, want_r[:, 0])
        err = np.concatenate([err_p, 0.3 * err_r])
        if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(np.cross(zc, zw)) < 2e-2:
            break
        mj.mj_jacSite(m, d, jacp, jacr, sid)
        j = np.vstack([jacp[:, :5], 0.3 * jacr[:, :5]])
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
        d.qpos[:5] = np.clip(d.qpos[:5] + dq, lo, hi)
    mj.mj_kinematics(m, d)
    r = d.site_xmat[sid].reshape(3, 3)
    last = float(
        np.linalg.norm(np.asarray(pos) - d.site_xpos[sid])
        + 0.05 * np.linalg.norm(np.cross(r[:, 2], want_r[:, 2]))
    )
    return d.qpos[:5].copy(), last


def _action(q5: np.ndarray, grip: float) -> dict[str, float]:
    a = {j: math.degrees(float(q5[i])) for i, j in enumerate(JOINTS[:-1])}
    a[JOINTS[-1]] = grip
    return a


def _collisions(sim: SO101Sim, waypoints: list[np.ndarray], samples: int = 10) -> int:
    """How many poses along the joint-space path through `waypoints` (jaws open) touch
    anything (deeper than a graze) other than the box resting on the floor."""
    mj, m = sim._mj, sim.model
    d = mj.MjData(m)
    d.qpos[:] = sim.data.qpos
    d.qpos[5] = sim.to_ctrl(_action(waypoints[0], OPEN))[5]
    box = m.body("box").id
    hits = 0
    for a, b in itertools.pairwise(waypoints):
        for t in np.linspace(0, 1, samples, endpoint=False)[1:]:
            d.qpos[:5] = a + (b - a) * t
            mj.mj_forward(m, d)
            for c in d.contact[: d.ncon]:
                pair = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                if pair != {0, box} and c.dist < -PENETRATION_M:
                    hits += 1
                    break
    return hits


def scripted_pick(
    sim: SO101Sim, hover: float = 0.07, steps: int = 20, other: bool = False
) -> Iterator[dict]:
    """Actions for one pick from the current state; the box pose is read from the simulator.

    With `other`, grip across a face next to the usual one (90 degrees of wrist roll away), as a
    second demonstrator might: just as valid on a square box. Falls back to the usual face when
    no adjacent face is within reach."""
    a = sim._box_q
    box = sim.data.qpos[a : a + 3].copy()
    w, z = sim.data.qpos[a + 3], sim.data.qpos[a + 6]
    yaw = 2 * math.atan2(z, w)
    q = sim.data.qpos[:5].copy()
    # A square box can be gripped across any face. Of the faces the arm reaches about as well as
    # the best one, take the least wrist roll: the same box pose then always maps to the same
    # grasp, instead of wrist angles about 300 degrees apart that a learned policy averages.
    options = []
    for k in range(4):
        theta = yaw + k * math.pi / 2
        site = box - target_rotation(theta) @ np.array([0.0, 0.0, CENTER])  # jaws around the box
        grasp, err = ik(sim, site + np.array([0, 0, -0.005]), theta, q)
        options.append((err, theta, site, grasp))
    reach = min(o[0] for o in options) + ROLL_SLACK_M
    # Near the base, a face's path can fold the wrist camera into the shoulder or swing the jaws
    # into the box on the way down; prefer a face whose whole approach touches nothing.
    paths = []
    for _, theta, site, grasp in (o for o in options if o[0] <= reach):
        above, _ = ik(sim, site + np.array([0, 0, hover]), theta, grasp)
        down, prev = [], above  # straight down: IK at falling heights, not one joint-space sweep
        for h in np.linspace(hover, 0.0, DESCENT + 1)[1:-1]:
            prev, _ = ik(sim, site + np.array([0, 0, h]), theta, prev)
            down.append(prev)
        down.append(grasp)
        hits = _collisions(sim, [q, above, *down])
        paths.append((hits > 0, abs(grasp[4]), hits, theta, site, above, down))
    best = min(paths, key=lambda p: (p[0], p[1], p[2]))
    if other:
        side = [  # the faces 90 degrees either side of the usual one
            p for p in paths
            if abs(math.remainder(p[3] - best[3], math.pi)) > math.pi / 4
        ]  # fmt: skip
        best = min(side, key=lambda p: (p[0], p[1], p[2])) if side else best
    _, _, _, theta, site, above, down = best
    grasp = down[-1]
    lifted, _ = ik(sim, site + np.array([0, 0, hover + 0.03]), theta, grasp)
    per = steps // DESCENT
    plan = [
        (above, OPEN, steps * 2),
        *[(w, OPEN, per) for w in down],
        (grasp, OPEN, steps // 2),  # settle before closing
        (grasp, CLOSED, steps // 2),
        (lifted, CLOSED, steps),
    ]  # keep plan_steps() in step with these lengths
    cur = q
    for goal, grip, n in plan:
        for i in range(1, n + 1):
            yield _action(cur + (goal - cur) * i / n, grip)
        cur = goal
    while True:  # hold until the episode ends
        yield _action(cur, CLOSED)


def plan_steps(steps: int = 20) -> int:
    """How many actions `scripted_pick` sends before it starts holding."""
    return steps * 2 + steps + steps // 2 + steps // 2 + steps


def run_scripted(
    sim: SO101Sim, placement: dict, record: Callable[[dict, dict], None] | None = None,
    full: bool = False, other: bool = False,
) -> bool:  # fmt: skip
    """One scripted episode at a placement; `record(observation, action)` sees every step.

    By default the episode ends when the box is lifted `sim.lift_m`, as a policy's would. With
    `full`, the whole plan and a hold run, and success is judged at the end: demonstrations
    recorded that way show the full lift (about 11 cm), not a lift that stops at the success
    line, which taught a policy to stop just short of it."""
    if not full:
        sim.start_episode(placement=placement)
        for act in scripted_pick(sim, other=other):
            if record is not None:
                record(sim.get_observation(), act)
            sim.send_action(act)
            if sim.episode_ended:
                break
        return bool(sim.latest.is_success[0])
    line, sim.lift_m = sim.lift_m, math.inf  # the episode must not end at the line
    try:
        sim.start_episode(placement=placement)
        for act in itertools.islice(scripted_pick(sim, other=other), plan_steps() + HOLD):
            if record is not None:
                record(sim.get_observation(), act)
            sim.send_action(act)
            if sim.episode_ended:  # out of time
                break
        return sim.box_lift() >= line
    finally:
        sim.lift_m = line


class Recorded(NamedTuple):
    kept: int  # successful picks saved as demos
    tried: int  # attempts, failed ones included
    other: int  # kept demos that gripped across the adjacent face


def record_dataset(
    root, n: int, seed: int = 0, size: tuple[int, int] = (240, 320), task: str = "pick up the box",
    fps: int = 30, repo_id: str = "local/so101_sim_pick", other_grip: float = 0.0,
) -> Recorded:  # fmt: skip
    """Record `n` successful scripted picks as a LeRobot dataset at `root` (failed attempts are
    skipped and counted). Placements come from relia's schedule with `seed`, so they are the same
    draws a race-real session uses. `other_grip` is the share of attempts that grip across an
    adjacent face (seeded; 0 leaves every demo as before). Other-grip attempts can fail more
    often, so the kept share may differ from it: `other` counts the kept ones, and with a share
    set, `relia_grips.json` at `root` lists which episodes took it (ground truth for a demo
    check; LeRobot ignores the file)."""
    import json
    import random

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    from relia.races.real import Workspace, schedule

    sim = SO101Sim(fps=fps, max_s=10.0, size=size)
    features = {
        **hw_to_dataset_features(sim.action_features, ACTION),
        **hw_to_dataset_features(sim.observation_features, OBS_STR),
    }
    ds = LeRobotDataset.create(
        repo_id, fps, features, root=root, robot_type=sim.robot_type, image_writer_threads=4
    )
    kept = tried = kept_other = 0
    other_episodes: list[int] = []
    pick_other = random.Random(f"other-grip-{seed}")
    for pair in schedule(seed, 10 * n, Workspace()):
        if kept >= n:
            break
        tried += 1
        frames: list[dict] = []

        def rec(obs: dict, act: dict, frames: list[dict] = frames) -> None:
            frame = {
                **build_dataset_frame(features, obs, prefix=OBS_STR),
                **build_dataset_frame(features, act, prefix=ACTION),
                "task": task,
            }
            frames.append(frame)

        other = other_grip > 0 and pick_other.random() < other_grip
        if not run_scripted(sim, pair.placement, rec, full=True, other=other):
            continue
        for f in frames:
            ds.add_frame(f)
        ds.save_episode(parallel_encoding=False)  # a worker process kept dying mid-recording
        if other:
            other_episodes.append(kept)  # the episode index this demo was saved under
        kept += 1
        kept_other += other
    ds.finalize()
    sim.disconnect()
    if other_grip > 0:
        grips = {"other_grip": other_grip, "other_episodes": other_episodes}
        (Path(root) / "relia_grips.json").write_text(json.dumps(grips) + "\n")
    return Recorded(kept, tried, kept_other)

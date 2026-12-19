"""Before the first scripted pick on a real arm: does each joint move the way the simulator says?

`relia replay-scripted` sends the simulator's plan to the arm at full speed. If a joint's
direction or zero differs from the simulator's, the arm goes somewhere else, fast. This check
moves one joint at a time, slowly (each step capped), from the middle of every joint's range to
a small turn of that joint alone, and saves the simulator's picture of each pose. The operator
says whether the arm matches the picture; the arm's own reading says whether it got there.
No box, no policy."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from relia.sim.so101_sim import JOINTS

MIDDLE = {**dict.fromkeys(JOINTS[:-1], 0.0), JOINTS[-1]: 50.0}  # degrees; gripper half open
TURN = {"wrist_roll.pos": 30.0, "gripper.pos": 30.0}  # others: the --step
SLOW = 10.0  # degrees per second, for the moves to and from wherever the arm rests
OPEN = 60.0  # gripper (0 closed, 100 open): wide enough to let go of the box


@dataclass
class Pose:
    name: str
    goal: dict[str, float]
    note: str


def poses(step: float = 20.0) -> list[Pose]:
    """The middle pose, then each joint turned alone by `step` (wrist roll and gripper 30), each
    followed by the middle again so every turn starts from the same place."""
    out = [Pose("middle", dict(MIDDLE), "every joint at the middle of its range")]
    for j in JOINTS:
        d = TURN.get(j, step)
        verb = "opened" if j == "gripper.pos" else "turned"
        unit = "" if j == "gripper.pos" else "°"
        out.append(Pose(j.split(".")[0], {**MIDDLE, j: MIDDLE[j] + d},
                        f"{j.split('.')[0]} {verb} +{d:g}{unit} from the middle"))  # fmt: skip
        out.append(Pose("middle", dict(MIDDLE), "back to the middle"))
    return out


def move(
    robot,
    goal: dict[str, float],
    seconds: float = 3.0,
    fps: int = 30,
    cap: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
    speed: float | None = None,
) -> dict[str, float]:
    """A straight-line move from the arm's reading to `goal` over `seconds`, no joint changing
    by more than `cap` degrees in one step, nor faster than `speed` degrees a second if given
    (a longer move just takes longer). Returns the reading after a short hold."""  # fmt: skip
    now = robot.get_observation()
    start = {j: float(now[j]) for j in JOINTS}
    far = max(abs(goal[j] - start[j]) for j in JOINTS)
    slow = round(far / speed * fps) if speed else 0
    n = max(1, round(seconds * fps), int(-(-far // cap)), slow)
    for k in range(1, n + 1):
        robot.send_action({j: start[j] + (goal[j] - start[j]) * k / n for j in JOINTS})
        sleep(1 / fps)
    for _ in range(fps // 2):  # hold half a second, then read where it settled
        robot.send_action(dict(goal))
        sleep(1 / fps)
    after = robot.get_observation()
    return {j: float(after[j]) for j in JOINTS}


def check(robot, steps: list[Pose], picture: Callable[[Pose, int], str], ask: Callable[[str], str],
          say: Callable[[str], None], seconds: float = 3.0, fps: int = 30,
          sleep: Callable[[float], None] = time.sleep) -> list[dict]:  # fmt: skip
    """Move through `steps`; after each turn, ask whether the arm matches the simulator's
    picture. `q` stops. The first move (from wherever the arm rests, before any direction is
    known) and the move back go at most `SLOW` degrees a second. However it ends, the arm goes
    back to where it started, so it rests there when lerobot turns its torque off on disconnect
    (from a raised pose it would drop). Returns one result per pose reached."""
    rest = reading(robot)
    try:
        return _check(robot, steps, picture, ask, say, seconds, fps, sleep)
    finally:
        park(robot, rest, say, fps, sleep)


def reading(robot) -> dict[str, float]:
    now = robot.get_observation()
    return {j: float(now[j]) for j in JOINTS}


# Degrees from rest that count as parked. Real servos settle 3.3-3.4 degrees off rest under
# gravity on shoulder_lift and elbow_flex; 5 matches check-pose's tolerance (gripper: percent,
# 10 as in verdict).
AT_REST = 5.0
AT_REST_GRIPPER = 10.0


def park(robot, rest: dict[str, float], say: Callable[[str], None], fps: int = 30,
         sleep: Callable[[float], None] = time.sleep) -> None:  # fmt: skip
    """Back to `rest` at most `SLOW` degrees a second, before lerobot turns the torque off on
    disconnect (from a raised pose the arm would drop). The gripper opens first, where the arm
    is, so a held box drops there instead of being carried into the base. Never raises: a
    failure is said, so the caller still disconnects and any earlier error is the one that
    shows."""
    g = JOINTS[-1]
    try:
        here = reading(robot)
        if all(abs(here[j] - rest[j]) <= (AT_REST_GRIPPER if j == g else AT_REST) for j in JOINTS):
            return  # parked after the last episode already: no second gripper cycle on exit
        say("Going back to where the arm started, slowly.")
        opened = max(here[g], OPEN)
        move(robot, {**here, g: opened}, 1.0, fps, sleep=sleep)
        move(robot, {**rest, g: opened}, 0, fps, sleep=sleep, speed=SLOW)
        move(robot, rest, 1.0, fps, sleep=sleep)
    except Exception as exc:
        say(f"Could not move the arm back ({exc}); support it before it powers off.")


def _check(robot, steps, picture, ask, say, seconds, fps, sleep) -> list[dict]:
    results = []
    for i, p in enumerate(steps):
        path = picture(p, i)
        if i == 0:
            say(f"First, every joint to the middle of its range, at most {SLOW:g}°/s.")
        reading = move(robot, p.goal, seconds, fps, sleep=sleep, speed=SLOW if i == 0 else None)
        off = {j: round(reading[j] - p.goal[j], 1) for j in JOINTS}
        worst = max(off, key=lambda j: abs(off[j]))
        say(f"\n{i + 1}/{len(steps)} {p.note}. Picture: {path}")
        say(f"  reading vs goal: furthest {worst} {off[worst]:+.1f}")
        asked = p.name != "middle" or i == 0  # the returns to the middle aren't asked
        reply = "" if asked else "y"
        while reply not in ("y", "n", "q"):
            reply = ask("Does the arm match the picture? [y]es / [n]o / [q]uit: ")
            reply = reply.strip().lower()[:1]
        results.append({"pose": p.name, "goal": p.goal, "reading": reading, "off": off,
                        "matches": reply == "y" if asked else None})  # fmt: skip
        if reply == "q":
            break
    return results


def verdict(
    results: list[dict], tolerance: float = 5.0, gripper_tolerance: float = 10.0
) -> tuple[bool, list[str]]:
    """Passed when every asked pose matched its picture and every joint's reading came within
    `tolerance` degrees of its goal (the gripper, 0 to 100, within `gripper_tolerance`); else the
    lines that say which joint to look at."""
    lines = []
    for r in results:
        if r["matches"] is False:
            lines.append(f"{r['pose']}: did not match the picture. Its direction or zero "
                         f"differs from the simulator's; calibrate it again (lerobot-calibrate) "
                         f"and check the motor's wiring before any scripted pick.")  # fmt: skip
        far = {j: v for j, v in r["off"].items()
               if abs(v) > (gripper_tolerance if j == "gripper.pos" else tolerance)}  # fmt: skip
        for j, v in far.items():
            lines.append(f"{r['pose']}: {j} stopped {v:+.1f} from its goal (blocked, at a "
                         f"limit, or not holding torque).")  # fmt: skip
    asked = [r for r in results if r["matches"] is not None]
    done = len([r for r in asked if r["pose"] != "middle"]) == len(JOINTS)
    if not done:
        lines.append(f"stopped after {len(asked)} of {len(JOINTS) + 1} checks; run it again.")
    return not lines, lines

"""Replay the scripted pick on a robot: does the arm do what the simulator says, with no policy?

The scripted pick (`so101_demo.scripted_pick`) plans a top-down grasp from where the sheet says
the box is. Planned in the simulator and sent to the real follower joint by joint, the same
actions should lift the box on both, if the arm's zeros and joint directions match the
simulator's and the sheet sits where relia thinks it does. Run the same placements with
`--robot so101-sim` and `--robot so101`, then `relia compare` the two runs: the placements that
lift only in sim (or only on the arm) point at calibration, the sheet, or physics the sim lacks.
No learned policy is involved, so a gap here is the setup, not the model."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from relia.core import store
from relia.races.real import Mark, Operator, Pair, RobotRun, _reset, _row
from relia.sim.so101_demo import HOLD, plan_steps, scripted_pick
from relia.sim.so101_sim import JOINTS, SO101Sim

NAME = "scripted"
MAX_REDOS = 3


def plan(sim: SO101Sim, placement: dict) -> tuple[list[dict[str, float]], bool]:
    """The scripted pick's actions for a placement, and whether the simulator lifts the box."""
    sim.start_episode(placement=placement)
    actions = list(itertools.islice(scripted_pick(sim), plan_steps() + HOLD))
    sim.start_episode(placement=placement)
    for act in actions:
        sim.send_action(act)
        if sim.episode_ended:
            break
    return actions, bool(sim.latest.is_success[0])


@dataclass
class Replay:
    """`run(policy, pair)` as relia's robots have it. With no `robot`, the simulator's own
    outcome is the result; with a connected lerobot robot, the planned actions are sent to it at
    `fps`, after a slow move from wherever the arm is to the plan's first pose."""

    sim: SO101Sim
    robot: object | None = None
    fps: int = 30
    ramp_s: float = 3.0
    sleep: Callable[[float], None] = time.sleep
    sim_ok: dict[int, bool] = field(default_factory=dict)
    rest: dict[str, float] | None = None  # the real arm's joints at connect

    def reset(self) -> None:
        """Back to rest after an episode is marked, so the next placement starts from the same
        pose and the box is let go of first (see `pose.park`)."""
        if self.robot is not None and self.rest is not None:
            from relia.sim.pose import park

            park(self.robot, self.rest, print, self.fps, self.sleep)

    def run(self, policy: str, pair: Pair) -> RobotRun:
        actions, ok = plan(self.sim, pair.placement)
        self.sim_ok[pair.index] = ok
        if self.robot is None:
            return RobotRun(steps=len(actions), truth=ok, env="sim")
        t0 = time.perf_counter()
        now = self.robot.get_observation()
        start = {j: float(now[j]) for j in JOINTS}
        n = max(1, round(self.ramp_s * self.fps))
        first = actions[0]

        def at(k: int) -> dict[str, float]:
            return {j: start[j] + (first[j] - start[j]) * k / n for j in JOINTS}

        ramp = [at(k) for k in range(1, n)]  # the plan's first action ends it
        for act in ramp + actions:
            tick = time.perf_counter()
            self.robot.send_action(act)
            self.sleep(max(0.0, 1 / self.fps - (time.perf_counter() - tick)))
        return RobotRun(steps=len(actions), wall_s=time.perf_counter() - t0, env="real")


def replay(
    runner: Replay, operator: Operator, task: str, pairs: list[Pair], out: Path | None,
    made_by: dict | None = None,
) -> list[store.Episode]:  # fmt: skip
    """One scripted episode per placement, marked by the operator (or the simulator), written as
    relia rows under <out>/scripted, so `relia compare` pairs a sim run with an arm run."""
    path = out / NAME / "episodes.jsonl" if out is not None else None
    rows = store.read(path) if path is not None and path.exists() else []
    for pair in pairs[len(rows) :]:  # rerunning the same command continues where it stopped
        redos = 0
        while True:
            operator.place(pair, NAME)
            run = runner.run(NAME, pair)
            mark: Mark = operator.mark(pair, NAME, run)
            _reset(runner)
            if mark != "redo":
                break
            redos += 1
            if redos >= MAX_REDOS:
                raise RuntimeError(f"placement {pair.index} was redone {redos} times")
        row = _row(NAME, NAME, task, pair, run, mark == "success", operator.name, redos,
                   made_by=made_by)  # fmt: skip
        if path is not None:
            store.append(path, [row])
        rows.append(row)
    return rows

"""Compare two policies on a real robot, with a person resetting the scene and marking success.

Each pair starts from a fresh random placement of the object, drawn from the workspace and
seeded, so the schedule can be reproduced. A person places the object, both policies run from
that same placement (in a random, balanced order), and the paired test is checked after every
pair. Fresh placements make the pairs independent, which the anytime-valid test needs; a few
fixed marks would repeat after one lap and the test could not count them.

The robot and the person are passed in, so this module imports without torch, lerobot or a
connected arm; tests use FakeRobot and a scripted operator."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from relia.core import store
from relia.core.stats import Sequential, e_value_paired, sequential_paired

MAX_REDOS = 5  # redos of one pair before asking the person to check the setup
Mark = str  # "success" | "fail" | "redo"
MARKS = ("success", "fail", "redo")


@dataclass(frozen=True)
class Workspace:
    """Where the object may start, in mm from the sheet's origin, and its rotation in degrees.
    Draws snap to a grid a person can hit quickly."""

    x_mm: tuple[float, float] = (0.0, 200.0)
    y_mm: tuple[float, float] = (0.0, 150.0)
    yaw_deg: tuple[float, float] = (0.0, 90.0)
    snap_mm: float = 10.0
    snap_deg: float = 15.0

    def draw(self, rng: random.Random) -> dict:
        def snapped(lo: float, hi: float, step: float) -> float:
            if step <= 0:
                return round(rng.uniform(lo, hi), 1)
            k = int((hi - lo) // step)
            return round(lo + step * rng.randint(0, k), 1)

        return {
            "x_mm": snapped(*self.x_mm, self.snap_mm),
            "y_mm": snapped(*self.y_mm, self.snap_mm),
            "yaw_deg": snapped(*self.yaw_deg, self.snap_deg),
        }


@dataclass(frozen=True)
class Pair:
    index: int
    placement: dict
    order: str  # "ab": A runs first; "ba": B runs first


def schedule(seed: int, n: int, workspace: Workspace) -> list[Pair]:
    """n pairs, each with its own placement; in every block of two pairs one runs A first and
    one runs B first, so drift over a session (servo heat, light, reset habits) can't favor
    either side. The same seed always gives the same schedule."""
    rng = random.Random(seed)
    pairs = []
    for start in range(0, n, 2):
        orders = rng.sample(["ab", "ba"], 2)
        for j in range(min(2, n - start)):
            pairs.append(Pair(start + j, workspace.draw(rng), orders[j]))
    return pairs


@dataclass
class RobotRun:
    steps: int = 0
    wall_s: float = 0.0
    clip: str | None = None  # relative to the run folder
    truth: bool | None = None  # only a fake robot knows the outcome; a real one leaves it None
    env: str = "real"  # "sim" when a simulator ran the episode, so reports never call it real
    rewards: list = field(default_factory=list)  # stage per step, from a sim that records one
    contact_hold: int | None = None  # longest run of steps a robot part touched the object
    moved_mm: float | None = None  # furthest the object slid
    recorder: object = None  # clips.Recorder with the episode's frames, when asked to keep them
    envelope: dict = field(default_factory=dict)  # joints sent past the demos' range (envelope.py)


class Robot(Protocol):
    def run(self, policy: str, pair: Pair) -> RobotRun: ...


class Operator(Protocol):
    name: str

    def place(self, pair: Pair, policy: str) -> None: ...

    def mark(self, pair: Pair, policy: str, run: RobotRun) -> Mark: ...


@dataclass
class FakeRobot:
    """Succeeds with a fixed probability per policy; for tests and the demo."""

    p_success: dict[str, float]
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    steps: int = 200

    def run(self, policy: str, pair: Pair) -> RobotRun:
        return RobotRun(steps=self.steps, truth=self.rng.random() < self.p_success[policy])


@dataclass
class AutoOperator:
    """Marks what a fake robot reports; places nothing."""

    name: str = "auto"

    def place(self, pair: Pair, policy: str) -> None:
        pass

    def mark(self, pair: Pair, policy: str, run: RobotRun) -> Mark:
        if run.truth is None:
            raise ValueError("AutoOperator needs a robot that reports the outcome (FakeRobot)")
        return "success" if run.truth else "fail"


def policy_seed(pair: Pair) -> int:
    """The seed for a policy's own randomness (a diffusion policy's noise) on one pair: fixed by
    what the rows store (pair index and placement), so `relia verify` reruns draw the same noise."""
    import json
    import zlib

    return zlib.crc32(json.dumps([pair.index, pair.placement], sort_keys=True).encode())


# What rows made since 25 Nov 2026 record about their seeding: the policy's noise per pair
# (`policy_seed`), and stress draws per pair rather than per placement.
SEEDING = {"policy_seed": "pair", "stress_seed": "pair"}


def seeding_note(made: dict, identical: int, checked: int) -> str | None:
    """Why rows that don't reproduce may never have: made before relia seeded the policy."""
    if identical == checked or made.get("policy_seed") == "pair":
        return None
    return ("These rows were made before relia seeded the policy's own noise: a policy that "
            "samples its actions (diffusion) can't reproduce them; rerun it to get rows that "
            "can.")  # fmt: skip


def _row(
    name: str, policy: str, task: str, pair: Pair, run: RobotRun, ok: bool, operator: str,
    redos: int, blind: bool = False, made_by: dict | None = None, axis: str = "baseline",
    severity: float = 0.0, stress: dict | None = None,
) -> store.Episode:  # fmt: skip
    params = {"placement": pair.placement, "order": pair.order, "operator": operator,
              "redo": redos, "blind": blind}  # fmt: skip
    if stress:
        params["stress"] = dict(stress)
    if run.envelope:  # only when a command left the training range: quiet rows stay as before
        params["envelope"] = dict(run.envelope)
    label = None
    if run.rewards:  # a sim that records its stages: label the failure as gym runs do
        from relia.core.taxonomy import SO101_PICK, classify

        rules = SO101_PICK if (made_by or {}).get("robot") == "so101-sim" else task
        label = classify(rules, run.rewards, ok, run.contact_hold, run.moved_mm)
    return store.Episode(
        run=name, policy=policy, env=run.env, task=task, seed=pair.index, axis=axis,
        severity=float(severity), success=ok, steps=run.steps, rewards=list(run.rewards),
        label=label, clip=run.clip, wall_s=run.wall_s, params=params,
        setup=dict(made_by or {}), contact_hold=run.contact_hold, moved_mm=run.moved_mm,
    )  # fmt: skip


def rerun(robot: Robot, eps: list[store.Episode], stress=lambda: None):
    """A `relia verify` runner for rows a simulated robot made: each stored episode is rerun on
    its stored placement, and the simulator reports the outcome again. `stress()` gives the
    stress parameters the last episode drew, for rows made under a stress axis."""
    stored = {(e.cell, e.seed): e for e in eps}

    def run(cell: tuple[str, float], seeds: list[int]) -> list[store.Episode]:
        out = []
        for seed in seeds:
            old = stored[(cell, seed)]
            pair = Pair(seed, old.params["placement"], old.params.get("order", "ab"))
            r = robot.run(old.policy, pair)
            out.append(_row(old.run, old.policy, old.task, pair, r, bool(r.truth), "sim", 0,
                            made_by=old.setup, axis=old.axis, severity=old.severity,
                            stress=stress()))  # fmt: skip
        return out

    return run


def _resume(out: Path, names: tuple[str, str], pairs: list[Pair]) -> tuple[list, list]:
    """Rows of the pairs already finished in an earlier session. A pair is finished only when
    both policies have a row for it. A row whose partner never got written (the session stopped
    between the two episodes) moves to orphans.jsonl and its pair runs again, so the two files
    always hold the same pairs."""
    paths = [out / n / "episodes.jsonl" for n in names]
    a, b = (store.read(p) if p.exists() else [] for p in paths)
    by_a = {e.seed: e for e in a}
    by_b = {e.seed: e for e in b}
    k = 0
    while k in by_a and k in by_b:
        k += 1
    for i in range(k):
        if i >= len(pairs) or by_a[i].params.get("placement") != pairs[i].placement:
            raise ValueError(
                f"{out} holds pairs from a different schedule (seed or workspace changed); "
                "use a new --out folder or the original settings"
            )
    keep_a, keep_b = [by_a[i] for i in range(k)], [by_b[i] for i in range(k)]
    for path, rows, keep in ((paths[0], a, keep_a), (paths[1], b, keep_b)):
        if len(rows) != len(keep):
            store.append(path.with_name("orphans.jsonl"), [e for e in rows if e.seed >= k])
            store.write(path, keep)
    return keep_a, keep_b


def _reset(robot) -> None:
    """After the person marks an episode (they see its end pose first), a real arm goes back to
    where it started: every episode, the next policy and a redo all start from the same pose,
    and the person never reaches under a raised arm to free the box. Robots without `reset`
    (fake, simulated) start each episode afresh anyway."""
    reset = getattr(robot, "reset", None)
    if reset is not None:
        reset()


def race_real(
    robot: Robot, operator: Operator, policies: tuple[str, str], names: tuple[str, str],
    task: str, pairs: list[Pair], out: Path | None, alpha: float = 0.05,
    on_pair: Callable[[int, list[bool], list[bool], float], None] | None = None,
    blind: bool = False, made_by: dict | None = None,
) -> tuple[Sequential, list[store.Episode], list[store.Episode]]:  # fmt: skip
    """Run pairs until the paired test decides or the schedule runs out. Both rows of a pair are
    written together after the second episode, so a stopped session never leaves half a pair,
    and rerunning with the same out folder continues where it stopped. A "redo" mark (robot
    fault, object knocked over before the start, misplaced) repeats the same pair and is
    counted in the rows, never dropped silently. Only the episode marked "redo" runs again.
    With `blind`, the person is told "first" or "second", never which policy ran; with the
    order randomized per pair, that says nothing about which policy it was."""
    a, b = _resume(out, names, pairs) if out is not None else ([], [])
    only_a = sum(x.success and not y.success for x, y in zip(a, b, strict=True))
    only_b = sum(y.success and not x.success for x, y in zip(a, b, strict=True))

    def decided() -> bool:
        return only_a != only_b and e_value_paired(only_a, only_b) >= 1 / alpha

    for pair in pairs[len(a) :]:
        if decided():
            break
        redos = 0
        runs: dict[int, tuple[RobotRun, Mark]] = {}
        for pos, side in enumerate((0, 1) if pair.order == "ab" else (1, 0)):
            shown = ("first", "second")[pos] if blind else names[side]
            while True:
                operator.place(pair, shown)
                run = robot.run(policies[side], pair)
                mark = operator.mark(pair, shown, run)
                if mark not in MARKS:
                    raise ValueError(f"mark must be one of {MARKS}, got {mark!r}")
                _reset(robot)
                if mark != "redo":
                    runs[side] = (run, mark)
                    break
                redos += 1
                if redos >= MAX_REDOS:
                    raise RuntimeError(
                        f"pair {pair.index} was redone {redos} times; check the robot and setup"
                    )
        ra, rb = (
            _row(names[s], policies[s], task, pair, runs[s][0], runs[s][1] == "success",
                 operator.name, redos, blind, made_by)
            for s in (0, 1)
        )  # fmt: skip
        if out is not None:
            store.append(out / names[0] / "episodes.jsonl", [ra])
            store.append(out / names[1] / "episodes.jsonl", [rb])
        a.append(ra)
        b.append(rb)
        only_a += ra.success and not rb.success
        only_b += rb.success and not ra.success
        if on_pair is not None:
            on_pair(len(a), [e.success for e in a], [e.success for e in b],
                    e_value_paired(only_a, only_b))  # fmt: skip
    v = sequential_paired(
        [e.success for e in a], [e.success for e in b], alpha, 1, names, unit="placements"
    )
    return v, a, b


def describe(placement: dict) -> str:
    return (
        f"x {placement['x_mm']:g} mm, y {placement['y_mm']:g} mm, rotated {placement['yaw_deg']:g}°"
    )


@dataclass
class TerminalOperator:
    """A person at the keyboard: told where to place the object, asked how each episode went."""

    name: str
    task: str
    total: int
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print

    def place(self, pair: Pair, policy: str) -> None:
        self.say(f"\nPair {pair.index + 1} of up to {self.total} · {policy}")
        self.ask(
            f"Reset for '{self.task}': object at {describe(pair.placement)}. Enter when ready "
        )

    def mark(self, pair: Pair, policy: str, run: RobotRun) -> Mark:
        while True:
            reply = self.ask(f"Did {policy} succeed? [y]es / [n]o / [r]edo this episode: ")
            mark = {"y": "success", "n": "fail", "r": "redo"}.get(reply.strip().lower()[:1])
            if mark:
                return mark
            self.say("Type y, n or r.")


def progress(
    names: tuple[str, str], alpha: float, blind: bool = False
) -> Callable[[int, list, list, float], None]:
    def line(n: int, a: list[bool], b: list[bool], e: float) -> None:
        if blind:  # no per-policy tallies while the person marking is kept blind
            print(f"  after {n} pairs: evidence {e:.1f} of {1 / alpha:.0f} needed")
            return
        only_a = sum(x and not y for x, y in zip(a, b, strict=True))
        only_b = sum(y and not x for x, y in zip(a, b, strict=True))
        print(
            f"  after {n} pairs: {names[0]} {sum(a)}/{n}, {names[1]} {sum(b)}/{n}; "
            f"{names[0]} alone {only_a}, {names[1]} alone {only_b}; "
            f"evidence {e:.1f} of {1 / alpha:.0f} needed"
        )

    return line


def sheet_html(ws: Workspace, task: str = "") -> str:
    """A page to print at 100% and tape under the arm: the workspace drawn in real millimetres
    (10 mm grid, labels every 50 mm, the origin), the allowed rotations, and a 100 mm bar to check
    the printer did not scale it. Placements from `schedule` are read off this sheet."""
    (x0, x1), (y0, y1) = ws.x_mm, ws.y_mm
    pad = 15.0
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad + 25

    def X(x: float) -> float:
        return pad + x - x0

    def Y(y: float) -> float:  # y grows away from the robot, drawn upward
        return pad + (y1 - y)

    lines = []
    step = ws.snap_mm if ws.snap_mm > 0 else 10.0
    x = x0
    while x <= x1 + 1e-9:
        major = round(x) % 50 == 0
        lines.append(f'<line x1="{X(x):g}" y1="{Y(y0):g}" x2="{X(x):g}" y2="{Y(y1):g}" '
                     f'class="{"major" if major else "minor"}"/>')  # fmt: skip
        if major:
            lines.append(f'<text x="{X(x):g}" y="{Y(y0) + 5:g}" class="lab">{x:g}</text>')
        x += step
    y = y0
    while y <= y1 + 1e-9:
        major = round(y) % 50 == 0
        lines.append(f'<line x1="{X(x0):g}" y1="{Y(y):g}" x2="{X(x1):g}" y2="{Y(y):g}" '
                     f'class="{"major" if major else "minor"}"/>')  # fmt: skip
        if major:
            lines.append(f'<text x="{X(x0) - 2:g}" y="{Y(y) + 1:g}" class="lab end">{y:g}</text>')
        y += step
    # rotations: rays from the origin at each allowed yaw
    ray = min(x1 - x0, y1 - y0) * 0.35
    a = ws.yaw_deg[0]
    dstep = ws.snap_deg if ws.snap_deg > 0 else 15.0
    while a <= ws.yaw_deg[1] + 1e-9:
        ex, ey = X(x0) + ray * math.cos(math.radians(a)), Y(y0) - ray * math.sin(math.radians(a))
        lines.append(
            f'<line x1="{X(x0):g}" y1="{Y(y0):g}" x2="{ex:.1f}" y2="{ey:.1f}" class="yaw"/>'
        )
        lines.append(f'<text x="{ex + 1.5:.1f}" y="{ey:.1f}" class="lab yawlab">{a:g}°</text>')
        a += dstep
    bar_y = Y(y0) + 14
    lines.append(f'<rect x="{X(x0):g}" y="{bar_y:g}" width="100" height="3" class="bar"/>')
    lines.append(f'<text x="{X(x0) + 102:g}" y="{bar_y + 2.6:g}" class="lab start">'
                 "this bar must measure 100 mm</text>")  # fmt: skip
    lines.append(f'<circle cx="{X(x0):g}" cy="{Y(y0):g}" r="1.6" class="origin"/>')
    title = f"relia placement sheet{': ' + task if task else ''}"
    note = (f"x {x0:g} to {x1:g} mm, y {y0:g} to {y1:g} mm (away from the robot), rotations "
            f"{ws.yaw_deg[0]:g} to {ws.yaw_deg[1]:g}°. Print at 100% / actual size, tape the dot "
            "under the robot's chosen origin, and place each object's centre on the grid point "
            "relia names, its front edge along the named angle.")  # fmt: skip
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Placement sheet</title>
<style>
@page {{ margin: 10mm; }}
body {{ font: 10pt system-ui, sans-serif; color: #111; background: #fff; margin: 0; }}
h1 {{ font-size: 12pt; font-weight: 500; margin: 0 0 2mm; }}
p {{ margin: 0 0 4mm; max-width: 180mm; color: #444; }}
svg {{ display: block; }}
.minor {{ stroke: #bbb; stroke-width: .15; }}
.major {{ stroke: #555; stroke-width: .3; }}
.yaw {{ stroke: #1a5fb4; stroke-width: .3; stroke-dasharray: 1 1; }}
.lab {{ font-size: 3px; fill: #333; text-anchor: middle; }}
.end {{ text-anchor: end; }} .start {{ text-anchor: start; }}
.yawlab {{ fill: #1a5fb4; text-anchor: start; }}
.bar {{ fill: #111; }} .origin {{ fill: #c01c28; }}
</style></head><body>
<h1>{title}</h1>
<p>{note}</p>
<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}mm" height="{h:g}mm" viewBox="0 0 {w:g} {h:g}">
{chr(10).join(lines)}
</svg>
</body></html>
"""

"""Commands outside the joint range the training demos covered.

A policy can drift smoothly past every position its demos ever reached without tripping a
per-step limit like `max_relative_target`. relia measures that and never changes a command:
clamping belongs in the robot driver or firmware, not inside the thing judging the policy.
Ranges and excursions are in the demos' own units: degrees on an SO-101 recorded with
`use_degrees`, or lerobot's normalized -100..100 by default. Pure numpy; no torch."""

from __future__ import annotations

import math

import numpy as np

MARGIN = 5.0  # report a joint only when a command lands this far past the demos' range


def bounds(actions, names: list[str]) -> dict[str, tuple[float, float]]:
    """Each joint's (min, max) over every step of the training demos' actions (steps x joints)."""
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != len(names):
        raise ValueError(f"actions have {a.shape[-1]} columns but {len(names)} names")
    if not len(a):
        raise ValueError("the demos have no actions to take joint ranges from")
    return {n: (float(a[:, j].min()), float(a[:, j].max())) for j, n in enumerate(names)}


def excursions(
    sent: list[dict[str, float]], limits: dict[str, tuple[float, float]], margin: float = MARGIN
) -> dict[str, dict]:
    """Joints whose commands went more than `margin` past the demos' range: the largest
    excursion and the steps beyond the margin, out of all steps sent. Empty when every command
    stayed within range + margin. The gripper (0-100, not degrees) and joints the demos don't
    name are left out. A non-finite command (NaN) counts as infinitely far."""
    out: dict[str, dict] = {}
    for name, (lo, hi) in limits.items():
        if "gripper" in name:
            continue
        past = [
            max(lo - a[name], a[name] - hi, 0.0) if math.isfinite(a[name]) else math.inf
            for a in sent
            if name in a
        ]
        beyond = [p for p in past if p > margin]
        if beyond:
            out[name] = {"past": round(max(beyond), 1), "steps": len(beyond), "of": len(sent)}
    return out


def sentence(found: dict[str, dict]) -> str:
    """One line for the operator after an episode; empty when nothing left the range."""
    if not found:
        return ""
    parts = [
        f"{n} up to {v['past']:g} past the demos' range ({v['steps']} of {v['of']} steps)"
        for n, v in found.items()
    ]
    return (
        "Outside the training range: " + "; ".join(parts)
        + " (in the demos' units; commands sent unchanged)"
    )  # fmt: skip


START_MARGIN = 15.0  # degrees past the demos' start range before the start pose is flagged
START_MARGIN_GRIPPER = 20.0  # the gripper is 0-100 (percent open), not degrees


def start_bounds(starts, names: list[str]) -> dict[str, tuple[float, float]]:
    """Each joint's (min, max) over the demos' first frames (episodes x joints): where the
    training demos start."""
    return bounds(starts, names)


def check_start_pose(
    reading: dict[str, float],
    limits: dict[str, tuple[float, float]],
    margin: float = START_MARGIN,
    gripper_margin: float = START_MARGIN_GRIPPER,
) -> list[str]:
    """One line per joint whose reading sits more than its margin outside the demos' start
    range, naming the reading and the range; empty when the arm starts where the demos did.
    Joints the reading lacks are left out; a non-finite reading (NaN) is always flagged."""
    out = []
    for name, (lo, hi) in limits.items():
        if name not in reading:
            continue
        v = float(reading[name])
        m = gripper_margin if "gripper" in name else margin
        past = max(lo - v, v - hi, 0.0) if math.isfinite(v) else math.inf
        if past > m:
            how = f"{past:.0f} past" if math.isfinite(past) else "not a number, not"
            out.append(f"{name} is at {v:.0f}, {how} where the demos start ({lo:.0f} to {hi:.0f})")
    return out

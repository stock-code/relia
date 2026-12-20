"""Does a real SO-101's lerobot calibration put its joint zeros where the simulator's are?

lerobot (degrees mode) reads a joint's 0 as the middle of the range the person swept by hand
during `lerobot-calibrate`. The simulated SO-101 (MuJoCo Menagerie, from `so101_new_calib`) puts
0 at the middle of each joint's full range. The two agree only when the sweep reached both
hard stops: a sweep that stops short on one side moves the real zero by half the shortfall,
and the same policy then aims that many degrees off on the arm. This reads the calibration
file and bounds that shift per joint. Standard library only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TICKS = 4096  # STS3215: one turn

# Joint ranges of the simulated SO-101 (Menagerie robotstudio_so101 at relia's pinned commit),
# in degrees. wrist_roll is a full-turn motor in lerobot: its zero is the pose held during
# calibration, not a swept middle, so it is not checked here.
SIM_RANGE_DEG = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-96.83, 96.83),
    "wrist_flex": (-95.0, 95.0),
    "gripper": (-10.0, 100.0),
}


@dataclass(frozen=True)
class Joint:
    name: str
    swept_deg: float  # range recorded during calibration
    sim_deg: float  # the simulator's full range
    max_shift_deg: float  # how far the real zero can sit from the sim's, at most

    def line(self) -> str:
        return (
            f"{self.name:14s} swept {self.swept_deg:5.0f}° of the sim's {self.sim_deg:5.0f}°: "
            f"zero off by up to {self.max_shift_deg:.0f}°"
        )


def check(calibration: dict) -> list[Joint]:
    """One row per checked joint in a lerobot calibration (the saved JSON, as a dict)."""
    out = []
    for name, (lo, hi) in SIM_RANGE_DEG.items():
        motor = calibration.get(name)
        if motor is None:
            continue
        swept = (motor["range_max"] - motor["range_min"]) * 360 / TICKS
        sim = hi - lo
        # gripper: lerobot maps the swept range to 0..100 and the sim maps 0..100 to its range,
        # so a short sweep scales the opening instead of moving a zero; report the same bound
        out.append(Joint(name, swept, sim, abs(sim - swept) / 2))
    return out


def report(path: Path, tolerance_deg: float = 5.0) -> tuple[list[str], bool]:
    """Lines to print and whether every joint is within `tolerance_deg`."""
    joints = check(json.loads(Path(path).read_text()))
    if not joints:
        return [f"{path}: no SO-101 joints found (is this an SO-101 follower calibration?)"], False
    lines = [j.line() for j in joints]
    off = [j for j in joints if j.max_shift_deg > tolerance_deg]
    # A short sweep moves the zero, and sweeping to both stops fixes it. A sweep wider than the
    # sim's range means the real joint travels further than the model: it already reached both
    # stops, so recalibrating can't change it, and its zero is checked on the arm instead.
    bad = [j for j in off if j.swept_deg < j.sim_deg]
    wide = [j for j in off if j.swept_deg >= j.sim_deg]
    for j in wide:
        lines.append(
            f"{j.name} travels {j.swept_deg - j.sim_deg:.0f}° further than the simulator's model; "
            "recalibrating can't shrink that. Check its zero on the arm with relia check-pose."
        )
    if bad:
        lines.append(
            f"{len(bad)} joint{'s' * (len(bad) != 1)} could sit more than {tolerance_deg:.0f}° "
            "off the simulator's zero: rerun lerobot-calibrate and move "
            + ", ".join(j.name for j in bad)
            + " all the way to both stops. Sim results on these joints don't carry over yet."
        )
    else:
        lines.append(
            f"All joints{' but the wider ones' * bool(wide)} within {tolerance_deg:.0f}° of the "
            "simulator's convention (bound from the "
            "swept ranges; the physical stops themselves were not checked)."
        )
    return lines, not bad


# The fields lerobot saves per motor that set where a joint's zero and stops are.
_FIELDS = ("homing_offset", "range_min", "range_max")


def _deg(ticks: float) -> float:
    return ticks * 360 / TICKS


def diff_calibrations(current: dict, reference: dict, tolerance_deg: float = 5.0) -> list[dict]:
    """Per joint, how far a calibration moved from the one recorded with the demos, in degrees.

    Any robot: joints are matched by name. Each row is {"joint", "ok", "problem", "deltas"},
    where deltas holds homing_offset, range_min, range_max and center (the swept middle, which
    is lerobot's zero in degrees mode). A recalibration that shifts both stops by 20° keeps the
    sweep width, so check() can't see it; this does."""
    rows = []
    for name in sorted(set(reference) | set(current)):
        ref, cur = reference.get(name), current.get(name)
        if not isinstance(ref, dict) or not isinstance(cur, dict):
            missing = "the current" if not isinstance(cur, dict) else "the recorded"
            rows.append({"joint": name, "ok": False, "deltas": {},
                         "problem": f"not in {missing} calibration"})  # fmt: skip
            continue
        try:
            d = {f: _deg(float(cur[f]) - float(ref[f])) for f in _FIELDS}
            d["center"] = _deg(
                (float(cur["range_min"]) + float(cur["range_max"])
                 - float(ref["range_min"]) - float(ref["range_max"])) / 2
            )  # fmt: skip
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}: not a lerobot motor calibration ({exc!r})") from None
        problem = None
        if cur.get("drive_mode") != ref.get("drive_mode"):
            problem = f"drive_mode {ref.get('drive_mode')} -> {cur.get('drive_mode')}: reversed"
        else:
            moved = [f for f, v in d.items() if abs(v) > tolerance_deg]
            if moved:
                problem = "moved " + ", ".join(f"{f} {d[f]:+.1f}°" for f in moved)
        rows.append({"joint": name, "ok": problem is None, "deltas": d, "problem": problem})
    return rows


def report_diff(
    current_path: Path, reference_path: Path, tolerance_deg: float = 5.0
) -> tuple[list[str], bool]:
    """Lines to print and whether the current calibration matches the recorded one."""
    cur = json.loads(Path(current_path).read_text())
    ref = json.loads(Path(reference_path).read_text())
    if not isinstance(cur, dict) or not isinstance(ref, dict) or not ref:
        raise ValueError("a calibration file is a JSON object of motors")
    rows = diff_calibrations(cur, ref, tolerance_deg)
    lines = []
    for r in rows:
        if r["deltas"]:
            c = r["deltas"]["center"]
            line = f"{r['joint']:14s} zero {c:+6.1f}°"
        else:
            line = f"{r['joint']:14s}"
        lines.append(line + ("" if r["ok"] else f"  FAILED: {r['problem']}"))
    bad = [r["joint"] for r in rows if not r["ok"]]
    if bad:
        lines.append(
            f"{len(bad)} joint{'s differ' if len(bad) != 1 else ' differs'} from the calibration "
            f"the demos were recorded with (more than {tolerance_deg:g}°): "
            + ", ".join(bad)
            + ". The policy would aim that far off. Restore the recorded calibration file, or "
            "recalibrate and re-record."
        )
    else:
        lines.append(
            f"All {len(rows)} joints within {tolerance_deg:g}° of the recorded calibration "
            "(the file only; the arm itself was not moved)."
        )
    return lines, not bad


def check_file(current: str, recorded: str | None, tolerance: float):
    """(lines, ok): against the recorded calibration when given, else the simulator's zeros.
    Unreadable files raise ValueError."""
    try:
        if recorded:
            return report_diff(Path(current), Path(recorded), tolerance)
        return report(Path(current), tolerance)
    except (OSError, ValueError, AttributeError) as exc:  # JSONDecodeError is a ValueError
        which = f"{current} or {recorded}" if recorded else current
        raise ValueError(f"can't read the calibration {which}: {exc}") from None


def calibration_root() -> Path:
    """Where lerobot keeps calibrations, resolved as lerobot does (utils/constants.py):
    $HF_LEROBOT_CALIBRATION, else $HF_LEROBOT_HOME/calibration, else $HF_HOME/lerobot/calibration,
    else $XDG_CACHE_HOME (or ~/.cache)/huggingface/lerobot/calibration."""
    import os

    if os.getenv("HF_LEROBOT_CALIBRATION"):
        return Path(os.environ["HF_LEROBOT_CALIBRATION"]).expanduser()
    if os.getenv("HF_LEROBOT_HOME"):
        return Path(os.environ["HF_LEROBOT_HOME"]).expanduser() / "calibration"
    hf_home = os.getenv("HF_HOME") or os.path.join(
        os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface",
    )
    return Path(os.path.expandvars(hf_home)).expanduser() / "lerobot" / "calibration"


def resolve_calibration(value: str) -> Path:
    """A --calibration value as a file: a path as given; `auto` for the only robot calibration
    lerobot has saved; or a robot id (`follower`) or `<robot type>/<id>` (`so_follower/follower`)
    under the calibration root's robots/ folder. ValueError, naming what exists, otherwise."""
    given = Path(value).expanduser()
    if given.is_file():
        return given
    if value.endswith(".json") or value.count("/") > 1 or given.is_absolute():
        # a path, not a name: never swap in a cached calibration for a file that isn't there
        raise ValueError(f"no such calibration file: {value}")
    robots = calibration_root() / "robots"
    found = sorted(robots.glob("*/*.json"))

    def name(p: Path) -> str:
        return f"{p.parent.name}/{p.stem}"

    have = ", ".join(name(p) for p in found) or "none"
    if value == "auto":
        if len(found) == 1:
            return found[0]
        if not found:
            raise ValueError(
                f"auto: no lerobot calibration under {robots} (run lerobot-calibrate, or pass "
                "the calibration file)"
            )
        raise ValueError(f"auto: several lerobot calibrations ({have}); name one")
    match = [p for p in found if value in (name(p), p.stem)]
    if len(match) == 1:
        return match[0]
    if match:
        raise ValueError(f"{value!r} names several calibrations: {', '.join(map(name, match))}")
    raise ValueError(f"no file or lerobot calibration {value!r} (under {robots}: {have})")

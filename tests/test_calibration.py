"""Tester: a real arm's lerobot calibration vs the simulated SO-101's joint zeros."""

import json

from relia.checks.calibration import SIM_RANGE_DEG, TICKS, check
from relia.cli import main


def _cal(short_deg=0.0):
    """A calibration whose sweeps cover the sim's ranges, shoulder_lift short by `short_deg`."""
    out = {}
    for i, (name, (lo, hi)) in enumerate(SIM_RANGE_DEG.items(), start=1):
        span = hi - lo - (short_deg if name == "shoulder_lift" else 0.0)
        ticks = round(span * TICKS / 360)
        lo_t = 2048 - ticks // 2
        out[name] = {"id": i, "drive_mode": 0, "homing_offset": 0,
                     "range_min": lo_t, "range_max": lo_t + ticks}  # fmt: skip
    out["wrist_roll"] = {"id": 5, "drive_mode": 0, "homing_offset": 0, "range_min": 0,
                         "range_max": 4095}  # fmt: skip
    return out


def test_a_full_sweep_matches_the_simulator():
    assert all(j.max_shift_deg < 0.2 for j in check(_cal()))


def test_a_short_sweep_moves_the_zero_by_half_the_shortfall():
    lift = {j.name: j for j in check(_cal(short_deg=30))}["shoulder_lift"]
    assert abs(lift.max_shift_deg - 15) < 0.2


def test_the_command_fails_and_names_the_joint_to_redo(tmp_path, capsys):
    ok, bad = tmp_path / "ok.json", tmp_path / "bad.json"
    ok.write_text(json.dumps(_cal()))
    bad.write_text(json.dumps(_cal(short_deg=30)))
    assert main(["check-calibration", str(ok)]) == 0
    assert main(["check-calibration", str(bad)]) == 1
    said = capsys.readouterr().out
    assert "move shoulder_lift all the way to both stops" in said


def test_a_file_without_so101_joints_is_refused(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"left_arm": {}}))
    assert main(["check-calibration", str(f)]) == 1


def _wide(name, extra_deg):
    """A full calibration with one joint swept `extra_deg` wider (negative: shorter) than sim."""
    cal = _cal()
    lo, hi = SIM_RANGE_DEG[name]
    ticks = round((hi - lo + extra_deg) * TICKS / 360)
    cal[name]["range_min"], cal[name]["range_max"] = 2048 - ticks // 2, 2048 - ticks // 2 + ticks
    return cal


def test_a_joint_wider_than_the_simulator_passes_and_points_to_check_pose(tmp_path, capsys):
    """A real wrist_flex swept 205° of the sim's 190°: it reached both stops, so recalibrating
    can't fix it; its zero is checked against the arm with check-pose instead."""
    f = tmp_path / "wide.json"
    f.write_text(json.dumps(_wide("wrist_flex", 15)))
    assert main(["check-calibration", str(f)]) == 0
    said = capsys.readouterr().out
    assert "rerun lerobot-calibrate" not in said
    assert "wrist_flex" in said and "relia check-pose" in said


def test_a_short_wrist_sweep_still_fails(tmp_path, capsys):
    f = tmp_path / "short.json"
    f.write_text(json.dumps(_wide("wrist_flex", -20)))
    assert main(["check-calibration", str(f)]) == 1
    assert "move wrist_flex all the way to both stops" in capsys.readouterr().out


def test_the_help_points_at_lerobots_calibration_folder(capsys):
    import pytest

    with pytest.raises(SystemExit):
        main(["check-calibration", "--help"])
    said = capsys.readouterr().out
    assert "robots/so_follower/" in said and "so101_follower/" not in said


def _shift(cal, joint, field_deltas):
    out = json.loads(json.dumps(cal))
    for f, deg in field_deltas.items():
        out[joint][f] += round(deg * TICKS / 360)
    return out


def _pair(tmp_path, current, recorded):
    c, r = tmp_path / "current.json", tmp_path / "recorded.json"
    c.write_text(json.dumps(current))
    r.write_text(json.dumps(recorded))
    return str(c), str(r)


def test_against_an_identical_recorded_calibration_passes(tmp_path, capsys):
    c, r = _pair(tmp_path, _cal(), _cal())
    assert main(["check-calibration", c, "--against", r]) == 0
    out = capsys.readouterr().out
    assert "simulator" not in out and "within 5°" in out


def test_a_shift_that_keeps_the_sweep_width_fails_against_the_recording(tmp_path, capsys):
    """lerobot #5082: recalibrated between recording and inference, both stops 20° over.
    The sim check can't see it (same width); --against names the joint and the shift."""
    moved = _shift(_cal(), "elbow_flex", {"range_min": 20, "range_max": 20})
    c, r = _pair(tmp_path, moved, _cal())
    assert main(["check-calibration", c]) == 0  # the old check passes it
    capsys.readouterr()
    assert main(["check-calibration", c, "--against", r]) == 1
    out = capsys.readouterr().out
    assert "elbow_flex" in out and "center +20.0°" in out


def test_a_homing_offset_shift_fails(tmp_path, capsys):
    c, r = _pair(tmp_path, _shift(_cal(), "wrist_roll", {"homing_offset": 15}), _cal())
    assert main(["check-calibration", c, "--against", r]) == 1
    assert "homing_offset +15.0°" in capsys.readouterr().out


def test_a_missing_joint_or_reversed_drive_mode_fails(tmp_path, capsys):
    less = _cal()
    del less["gripper"]
    c, r = _pair(tmp_path, less, _cal())
    assert main(["check-calibration", c, "--against", r]) == 1
    assert "gripper" in capsys.readouterr().out
    flipped = _cal()
    flipped["wrist_flex"]["drive_mode"] = 1
    c, r = _pair(tmp_path, flipped, _cal())
    assert main(["check-calibration", c, "--against", r]) == 1
    assert "drive_mode 0 -> 1" in capsys.readouterr().out


def test_any_robots_joint_names_work(tmp_path):
    arm = {"left_waist": {"id": 1, "drive_mode": 0, "homing_offset": 10, "range_min": 100,
                          "range_max": 3900}}  # fmt: skip
    c, r = _pair(tmp_path, arm, arm)
    assert main(["check-calibration", c, "--against", r]) == 0
    c, r = _pair(tmp_path, _shift(arm, "left_waist", {"range_min": 9, "range_max": 9}), arm)
    assert main(["check-calibration", c, "--against", r]) == 1


def test_an_unreadable_recording_exits_2(tmp_path, capsys):
    c, _ = _pair(tmp_path, _cal(), _cal())
    junk = tmp_path / "junk.json"
    junk.write_text("{nope")
    for r in (str(junk), str(tmp_path / "missing.json")):
        assert main(["check-calibration", c, "--against", r]) == 2
        assert "Traceback" not in capsys.readouterr().err

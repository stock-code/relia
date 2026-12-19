"""Tester: a real arm's lerobot calibration vs the simulated SO-101's joint zeros."""

import json

from relia.calibration import SIM_RANGE_DEG, TICKS, check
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

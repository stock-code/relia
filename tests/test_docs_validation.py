"""docs/real-robot.md states how check-demos did on public teleop data, with intervals."""

from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "real-robot.md"


def test_check_demos_public_teleop_validation_is_documented():
    text = DOC.read_text()
    assert "### check-demos on public SO-101 teleop data" in text
    section = text.split("### check-demos on public SO-101 teleop data", 1)[1].split("\n## ", 1)[0]
    facts = ("0/12", "0–24%", "9/75", "6–21%", "2/50", "1–13%", "4/240", "1–4%", "963 demos")
    every_camera = ("first camera", "1/24", "1–20%", "12/75", "9–26%")
    for rate in (*facts, "3 were LeRobot v2.1", *every_camera):
        assert rate in section, rate
    assert "Not checked" in section

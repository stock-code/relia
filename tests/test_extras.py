"""The install the docs give for a real arm must carry the arm's motor driver."""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("extra", ["sim", "libero"])
def test_each_simulator_extra_installs_the_so101_motor_driver(extra):
    # race-real / replay-scripted --robot so101 import lerobot's Feetech bus; without
    # lerobot[feetech] the first arm command dies on "'rustypot' is required but not installed"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    lerobot = next(d for d in extras[extra] if d.startswith("lerobot["))
    assert "feetech" in {e.strip() for e in lerobot.split("[", 1)[1].split("]", 1)[0].split(",")}


@pytest.mark.parametrize("extra", ["sim", "libero"])
def test_each_simulator_extra_installs_what_recording_demos_needs(extra):
    # docs/real-robot.md records real demos with lerobot-record --display_data=true; lerobot's own
    # install for that is lerobot[core_scripts]: without viz it dies on "'rerun-sdk' is required"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lerobot = next(d for d in project["optional-dependencies"][extra] if d.startswith("lerobot["))
    extras = {e.strip() for e in lerobot.split("[", 1)[1].split("]", 1)[0].split(",")}
    assert {"hardware", "viz"} <= extras

"""The coding-agent skill names every command and the current install line.

Agents read skills/relia/SKILL.md instead of `relia --help`, so a command or option it leaves
out is one an agent never reaches for, and a stale install line fails on first contact."""

import contextlib
import io
import re
from pathlib import Path

from relia.cli import main

SKILL = (Path(__file__).resolve().parents[1] / "skills" / "relia" / "SKILL.md").read_text()


def _registered() -> list[str]:
    """Every subcommand argparse knows, from its "invalid choice" message (the help groups them)."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
        main(["zz-not-a-command"])
    listed = re.search(r"choose from (.*)\)", err.getvalue()).group(1)
    return [c.strip(" '") for c in listed.split(",")]


def _commands() -> list[str]:
    return _registered()


def test_every_command_is_in_the_skill():
    cmds = _commands()
    assert len(cmds) > 20
    missing = [c for c in cmds if not re.search(rf"`relia {re.escape(c)}(?![\w-])", SKILL)]
    assert not missing, f"skills/relia/SKILL.md never shows: {missing}"


def test_the_skill_installs_with_uv_tool_and_names_the_camera_extra():
    assert "uv tool install relia-robotics" in SKILL
    assert "relia-robotics[camera]" in SKILL
    assert "pip install relia-robotics`" not in SKILL  # bare pip trips PEP 668 on Homebrew


def test_the_skill_covers_recent_options():
    for text in ("vla-evaluation-harness", "--benchmark", "--calibration auto",
                 "--capture wrist=", "q01", "single-frame"):  # fmt: skip
        assert text in SKILL, text


def test_the_skill_covers_transfer_and_what_it_has_not_been_tried_on():
    row = next(x for x in SKILL.splitlines() if x.startswith("| Sim results and real-robot"))
    for text in ("--sim", "--real", "--pair", "--metric score", "--markdown", "--json",
                 "not yet tried on real-robot results"):  # fmt: skip
        assert text in row, text

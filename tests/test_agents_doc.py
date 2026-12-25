"""AGENTS.md and the README's prompt for coding agents: every command and flag they name exists,
the prompt leads to AGENTS.md, and no agent is told to move an arm on its own."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from relia.cli import main

ROOT = Path(__file__).resolve().parents[1]
AGENTS = (ROOT / "AGENTS.md").read_text() if (ROOT / "AGENTS.md").exists() else ""
README = (ROOT / "README.md").read_text()
RAW = "https://raw.githubusercontent.com/stock-code/relia/main/"


def _section() -> str:
    start = README.index("## Use it with a coding agent")
    return README[start : README.index("\n## ", start)]


def _prompt() -> str:
    return re.search(r"```text\n(.*?)```", _section(), re.S).group(1)


def _help(command: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as stop:
        main([command, "--help"])
    assert stop.value.code == 0, command
    return out.getvalue()


def _commands(text: str) -> list[tuple[str, list[str]]]:
    """Each `relia <command> ...` written as code: its name and its own flags (not those of a
    command it starts, after ` -- ` or inside quotes)."""
    found = []
    code = re.findall(r"```\w*\n(.*?)```", text, re.S) + re.findall(r"(?<!`)`([^`\n]+)`", text)
    for line in "\n".join(code).replace("\\\n", " ").splitlines():
        if m := re.match(r"\s*relia ([a-z][\w-]*)(.*)", line):
            rest = re.sub(r"'[^']*'|\"[^\"]*\"", "", m[2].split(" -- ")[0])
            found.append((m[1], re.findall(r"(?<!\S)--[a-z][\w-]*", rest)))
    return found


def test_every_command_and_flag_in_agents_md_exists():
    commands = _commands(AGENTS)
    assert {"check-demos", "check-eval", "check-server", "guard", "compare", "gate", "transfer",
            "demo"} <= {c for c, _ in commands}  # fmt: skip
    for command, flags in commands:
        text = _help(command)
        for flag in flags:
            assert re.search(rf"{re.escape(flag)}(?![\w-])", text), f"relia {command} {flag}"


def test_agents_md_routes_and_does_not_repeat_the_skill():
    assert f"{RAW}skills/relia/SKILL.md" in AGENTS  # an agent outside a checkout can fetch it
    assert "CONTRIBUTING.md" in AGENTS and "uv tool install relia-robotics" in AGENTS
    assert len(AGENTS.split()) < 650, "a router: details belong in skills/relia/SKILL.md"
    assert not re.search(r"\b0\.1\.\d", AGENTS), "a version number goes stale"
    for job in ("Validate", "Protect", "Evaluate"):
        assert job in AGENTS, job


def test_agents_md_is_right_about_exit_codes():
    text = " ".join(AGENTS.split())
    # check-eval exits 0 on a trap unless --strict; compare and transfer never exit 1 on a result
    assert "only with `--strict`" in text
    assert re.search(r"`relia compare`[^.]*`relia transfer`[^.]*exit 0", text)
    assert "`relia:`" in text  # an older command's exit 1 on bad input


def test_the_server_deadline_is_the_persons_own():
    # a fixed --fps and --chunk-size would pass a server that is too slow for their robot
    row = next(x for x in AGENTS.splitlines() if "relia check-server" in x)
    assert re.search(r"--fps <[^>]+> --chunk-size <[^>]+> --obs <[^>]+>", row)


def test_no_agent_moves_an_arm_on_its_own():
    for text in (AGENTS, _prompt()):
        flat = " ".join(text.split()).lower()
        assert re.search(r"(never|do not) start anything that moves a robot", flat)


def test_the_readme_prompt_follows_the_install_and_leads_to_agents_md():
    order = [README.index(h) for h in ("\n## Install", "\n## Use it with a coding agent",
                                       "\n## What you can do with it")]  # fmt: skip
    assert order == sorted(order)
    assert f"{RAW}AGENTS.md" in _prompt()
    assert "](https://github.com/stock-code/relia/blob/main/AGENTS.md)" in _section()
    assert len(_prompt().strip().splitlines()) <= 8


def test_the_docs_list_links_both_files():
    docs = README[README.index("## Documentation") : README.index("## How it works")]
    for f in ("AGENTS.md", "skills/relia/SKILL.md"):
        assert f"](https://github.com/stock-code/relia/blob/main/{f})" in docs, f

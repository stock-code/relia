"""Every `relia <command> --flag` in the README and docs is a flag that command has.

A renamed or removed flag otherwise lives on in the docs until someone types it, likely on the
day a real arm is on the bench. Only code (fenced blocks and inline `code`) is checked; quoted
strings inside a command (a lerobot-eval command line, a task text) are skipped."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from relia.cli import main

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "skills").rglob("*.md"))]  # fmt: skip
_HELP: dict[str, set[str] | None] = {}


def _flags(cmd: str) -> set[str] | None:
    """The flags `relia <cmd> --help` lists; None when <cmd> isn't a command."""
    if cmd not in _HELP:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with contextlib.suppress(SystemExit):
                main([cmd, "--help"])
        text = out.getvalue()
        _HELP[cmd] = set(re.findall(r"--[a-z][a-z0-9-]*", text)) if text else None
    return _HELP[cmd]


def _code(text: str) -> list[str]:
    """Fenced code blocks and inline code spans, with line continuations joined."""
    text = text.replace("\\\n", " ")
    fenced = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)
    rest = re.sub(r"```.*?```", "", text, flags=re.S)
    return fenced + re.findall(r"`([^`\n]+)`", rest)


def documented(paths=DOCS) -> list[tuple[str, str, str]]:
    """(file, command, flag) for every flag written after `relia <command>` in code."""
    found = []
    for path in paths:
        for code in _code(path.read_text()):
            for line in code.splitlines():
                # `inspect-robots analyze relia LOG`: relia there is an analyzer, not a command
                for m in re.finditer(r"(?<!analyze )\brelia ([a-z][a-z-]*)([^|;#]*)", line):
                    args = re.sub(r"'[^']*'|\"[^\"]*\"", "", m.group(2))
                    for flag in re.findall(r"(?<![\w.=-])--[a-z][a-z0-9-]*(?![\w.-])", args):
                        found.append((path.name, m.group(1), flag))
    return found


def test_the_scan_reads_commands_from_the_docs():
    seen = {(cmd, flag) for _, cmd, flag in documented()}
    assert {("race-real", "--demos"), ("pick", "--policy"), ("verify", "--batches")} <= seen


def test_a_stale_flag_is_caught(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("```bash\nuv run relia verify rows.jsonl --batchez 10\n```\n")
    missing = [(c, f) for _, c, f in documented([doc]) if f not in _flags(c)]
    assert missing == [("verify", "--batchez")]
    doc.write_text("`relia import out --policy.path=x` and `relia race-arm --a x`\n")
    assert [(c, f) for _, c, f in documented([doc])] == [("race-arm", "--a")]  # dotted: skipped
    assert _flags("race-arm") is None


@pytest.mark.parametrize("name", [p.name for p in DOCS])
def test_every_documented_flag_exists(name):
    path = next(p for p in DOCS if p.name == name)
    found = documented([path])
    unknown = sorted({f"relia {cmd}" for _, cmd, _ in found if _flags(cmd) is None})
    assert not unknown, f"{name} documents commands relia doesn't have: {unknown}"
    missing = [f"relia {cmd} {flag}" for _, cmd, flag in found if flag not in _flags(cmd)]
    assert not missing, f"{name} documents flags these commands don't have: {missing}"


def test_every_command_is_in_the_commands_page():
    """docs/commands.md says it lists every command: a new one shows up there or fails here."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
        main(["zz-not-a-command"])  # argparse's "invalid choice" message lists every command
    listed = re.search(r"choose from (.*)\)", err.getvalue()).group(1)
    cmds = [c.strip(" '") for c in listed.split(",")]
    page = (ROOT / "docs" / "commands.md").read_text()
    assert len(cmds) > 20
    missing = [c for c in cmds if not re.search(rf"\brelia {re.escape(c)}(?![\w-])", page)]
    assert not missing, f"docs/commands.md never shows: {missing}"

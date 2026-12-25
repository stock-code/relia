"""Tester: `relia --help` lists every command once, grouped by stage of work, and
`python -m relia` is the same command line without importing torch or a simulator."""

import contextlib
import io
import re
import subprocess
import sys

from relia.cli import HELP_GROUPS, main


def _registered() -> list[str]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
        main(["zz-not-a-command"])
    listed = re.search(r"choose from (.*)\)", err.getvalue()).group(1)
    return [c.strip(" '") for c in listed.split(",")]


def _help() -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
        main(["--help"])
    return out.getvalue()


def test_every_command_is_in_exactly_one_named_group():
    grouped = [c for _, names in HELP_GROUPS for c in names]
    assert len(grouped) == len(set(grouped)), "a command sits in two help groups"
    cmds = _registered()
    assert len(cmds) > 20
    assert sorted(grouped) == sorted(cmds), "add a new command to cli.HELP_GROUPS"
    text = _help()
    assert "Other:" not in text
    for title, names in HELP_GROUPS:
        assert f"  {title}:" in text
        for c in names:
            assert re.search(rf"^    {re.escape(c)} +\S", text, re.M), c


def test_help_is_grouped_not_one_flat_list():
    text = _help()
    assert "{run,report" not in text and "usage: relia [-h] [--version] <command>" in text
    assert text.index("Start and audit:") < text.index("Verify and audit labels:")


def test_a_command_still_has_its_own_help():
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
        main(["compare", "--help"])
    assert "--sequential" in out.getvalue()


def test_python_dash_m_relia_works_without_heavy_libraries():
    probe = (
        "import runpy, sys; sys.argv = ['relia', '--version']\n"
        "try:\n    runpy.run_module('relia', run_name='__main__')\n"
        "except SystemExit as e:\n    code = e.code\n"
        "heavy = [m for m in ('torch', 'mujoco', 'lerobot', 'gymnasium') if m in sys.modules]\n"
        "print(code, heavy)"
    )
    got = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert got.stdout.strip().endswith("0 []"), got.stdout + got.stderr
    assert got.stdout.startswith("relia ")
    for argv in (["--help"], ["--version"]):
        r = subprocess.run([sys.executable, "-m", "relia", *argv], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert (
        "Start and audit:"
        in subprocess.run(
            [sys.executable, "-m", "relia", "--help"], capture_output=True, text=True
        ).stdout
    )


def test_help_names_what_each_command_does_today():
    text = _help()
    line = {c: re.search(rf"^    {c} +(.*)$", text, re.M).group(1)
            for c in ("check-demos", "check-calibration", "drift", "report")}  # fmt: skip
    for c, words in {
        "check-demos": ("--stats-only", "LeRobot", "OpenPI", "GR00T"),
        "check-calibration": ("SO-101", "--against", "any arm"),
        "drift": ("success rate", "--metric score"),
        "report": ("HTML", "Markdown", "JSON"),
    }.items():
        for w in words:
            assert w in line[c], f"{c}: {w} is missing from: {line[c]}"
        assert len(line[c]) <= 120, f"{c}: {len(line[c])} characters is not one crisp line"
    intro = " ".join(text[: text.index("options:")].split())
    for w in ("dataset", "eval command", "policy server", "compare", "gate"):
        assert w in intro, f"{w} is missing from: {intro}"


def test_the_command_list_names_the_flags_for_a_problem_people_search_for(capsys):
    with contextlib.suppress(SystemExit):
        main(["--help"])
    listed = {x.split()[0]: x for x in capsys.readouterr().out.splitlines() if x.startswith("    ")}
    for cmd, flag in {
        "check-demos": "--videos-only",
        "check-server": "--obs",
        "check-view": "--sim-ref",
        "guard": "--sim-ref",
    }.items():
        assert flag in listed[cmd], listed[cmd]
        assert len(listed[cmd].split(None, 1)[1]) <= 120, listed[cmd]

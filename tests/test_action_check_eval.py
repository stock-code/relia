"""The check-eval Action's step (scripts/action_check_eval.sh): one lerobot-eval command, checked
with check-eval --markdown. No traps is pass, traps are traps (exit 1, or 0 when strict is false),
and anything relia could not check is an error (2), never a pass."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_action_gate import _outputs

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "action_check_eval.sh"
CLEAN = "lerobot-eval --policy.path=ckpt/act_aloha --env.type=aloha --env.task=AlohaTransferCube-v0"
TRAP = "lerobot-eval --policy.path=ckpt/smolvla_libero --env.type=libero"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def run(tmp_path, command, strict=None, summary=True, path=None):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/example_checkpoints.py"), str(tmp_path / "ckpt")],
        check=True,
    )
    out, summ = tmp_path / "out.txt", tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{path or Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "COMMAND": command,
        "GITHUB_OUTPUT": str(out),
    }
    for k in ("GITHUB_STEP_SUMMARY", "STRICT"):
        env.pop(k, None)
    if strict is not None:
        env["STRICT"] = strict
    if summary:
        env["GITHUB_STEP_SUMMARY"] = str(summ)
    p = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=tmp_path, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, _outputs(out.read_text())


def is_error(rc, log, got):
    assert rc == 2, log
    assert got["verdict"] == "error"
    assert got["markdown"].startswith("### relia check-eval: error")
    assert "| Policy |" not in got["markdown"] and "PASS" not in got["markdown"]


@pytest.mark.parametrize("strict", [None, "true", "false"])
def test_a_command_without_traps_passes(tmp_path, strict):
    rc, log, got = run(tmp_path, CLEAN, strict)
    assert rc == 0, log
    assert got["verdict"] == "pass"
    assert got["markdown"].startswith("### relia check-eval: PASS")
    assert (tmp_path / "summary.md").read_text() == got["markdown"] + "\n"


@pytest.mark.parametrize("strict", [None, "true"])
def test_traps_fail_the_step_by_default(tmp_path, strict):
    rc, log, got = run(tmp_path, TRAP, strict)
    assert rc == 1, log
    assert got["verdict"] == "traps"
    assert "FAIL" in got["markdown"].splitlines()[0] and "lerobot #5185" in got["markdown"]


def test_traps_only_warn_when_strict_is_false(tmp_path):
    rc, log, got = run(tmp_path, TRAP, "false")
    assert rc == 0, log
    assert got["verdict"] == "traps" and "lerobot #5185" in got["markdown"]


def test_a_command_over_several_lines_reads_as_the_shell_would(tmp_path):
    lines = CLEAN.replace(" --", " \\\n  --").replace("path=", "path \\\n    ")
    rc, log, got = run(tmp_path, lines + "\n")
    assert rc == 0, log
    assert got["verdict"] == "pass" and "ckpt/act_aloha" in got["markdown"]
    rc, log, got = run(tmp_path, TRAP.replace(" --", "\r\n  --") + "\r\n")  # a folded block, CRLF
    assert rc == 1, log
    assert got["verdict"] == "traps"


def test_flags_alone_are_a_command_not_an_option_of_relia(tmp_path):
    rc, log, got = run(tmp_path, TRAP.removeprefix("lerobot-eval "))
    assert rc == 1, log
    assert got["verdict"] == "traps"


@pytest.mark.parametrize(
    "command",
    ["", " \n ", "lerobot-eval --env.type=libero", "lerobot-eval --policy.path='ckpt",
     "lerobot-eval --policy.path=no_such_checkpoint --env.type=libero"],
)  # fmt: skip
def test_what_relia_cannot_check_is_an_error(tmp_path, command):
    for strict in ("true", "false"):
        is_error(*run(tmp_path / strict, command, strict))


def test_two_commands_are_refused_not_merged_into_the_last_one(tmp_path):
    """check-eval keeps the last value of a repeated flag: the trap in the first would be lost."""
    rc, log, got = run(tmp_path, f"{TRAP}\n{CLEAN}")
    is_error(rc, log, got)
    assert "one command" in got["markdown"]


def test_an_unknown_strict_value_is_an_error(tmp_path):
    rc, log, got = run(tmp_path, TRAP, "no")
    is_error(rc, log, got)
    assert "strict" in got["markdown"]


@pytest.mark.parametrize("code", [0, 1])
def test_relia_failing_to_start_is_an_error_not_a_verdict(tmp_path, code):
    fake = tmp_path / "bin" / "relia"
    fake.parent.mkdir()
    fake.write_text(f"#!/bin/sh\necho 'ModuleNotFoundError: numpy' >&2\nexit {code}\n")
    fake.chmod(0o755)
    rc, log, got = run(tmp_path, TRAP, path=fake.parent)
    is_error(rc, log, got)
    assert "ModuleNotFoundError" in got["markdown"]


def test_no_step_summary_outside_actions_is_fine(tmp_path):
    rc, log, got = run(tmp_path, CLEAN, summary=False)
    assert rc == 0, log
    assert got["verdict"] == "pass" and not (tmp_path / "summary.md").exists()


def test_the_action_wires_the_script_its_inputs_and_outputs():
    spec = (ROOT / "actions/check-eval/action.yml").read_text()
    for line in ("command:", "required: true", "strict:", 'default: "true"', "using: composite",
                 "COMMAND: ${{ inputs.command }}", "STRICT: ${{ inputs.strict }}",
                 "scripts/action_check_eval.sh",
                 "value: ${{ steps.check.outputs.verdict }}",
                 "value: ${{ steps.check.outputs.markdown }}"):  # fmt: skip
        assert line in spec, line
    assert "pip install" in spec and "/../.." in spec  # installs relia from this repo's root

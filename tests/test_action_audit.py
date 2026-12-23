"""The audit-datasets Action's step (scripts/action_audit.sh): one dataset per line (globs for
local paths), check-demos --stats-only --markdown on all of them, and its exit code kept: clean 0,
findings 1, unreadable input 2, never hidden as clean."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_action_gate import _outputs
from test_check_demos_batch import _lerobot, _mix

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "action_audit.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def run(tmp_path, datasets, summary=True):
    out, summ = tmp_path / "out.txt", tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "DATASETS": datasets,
        "GITHUB_OUTPUT": str(out),
    }
    env.pop("GITHUB_STEP_SUMMARY", None)
    if summary:
        env["GITHUB_STEP_SUMMARY"] = str(summ)
    p = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=tmp_path, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, _outputs(out.read_text())


def test_clean_mixture_is_clean_with_the_table(tmp_path):
    rc, log, got = run(tmp_path, "\n".join(_mix(tmp_path)) + "\n")
    assert rc == 0, log
    assert got["verdict"] == "clean"
    assert got["markdown"].startswith("### relia check-demos: PASS")
    assert "| Dataset | Format | Status | Findings |" in got["markdown"]
    assert (tmp_path / "summary.md").read_text() == got["markdown"] + "\n"


def test_a_trap_in_one_dataset_is_findings_and_exit_1(tmp_path):
    roots = _mix(tmp_path, trap=True)
    rc, log, got = run(tmp_path, f"  {roots[0]}  \n\n{roots[1]}\n{roots[2]}")
    assert rc == 1, log
    assert got["verdict"] == "findings"
    assert roots[0] in got["markdown"] and "lerobot #5289" in got["markdown"]


def test_one_dataset_gives_its_own_card(tmp_path):
    rc, log, got = run(tmp_path, _lerobot(tmp_path))
    assert rc == 0, log
    assert got["verdict"] == "clean" and "relia check-demos" in got["markdown"]


def test_a_glob_reads_every_matching_local_folder(tmp_path):
    _lerobot(tmp_path / "a")
    _lerobot(tmp_path / "b", trap=True)
    rc, log, got = run(tmp_path, "*/*/ds")
    assert rc == 1, log
    assert got["markdown"].count("| lerobot |") == 2


@pytest.mark.parametrize("datasets", ["no_such_dataset_dir", "", "  \n \n"])
def test_unreadable_or_no_input_is_an_error_not_clean(tmp_path, datasets):
    rc, log, got = run(tmp_path, datasets)
    assert rc == 2, log
    assert got["verdict"] == "error"
    assert "relia check-demos: error" in got["markdown"]
    assert "PASS" not in got["markdown"] and "| Dataset |" not in got["markdown"]


def test_one_bad_input_among_good_ones_is_an_error(tmp_path):
    roots = _mix(tmp_path)
    rc, log, got = run(tmp_path, "\n".join([*roots, str(tmp_path / "missing")]))
    assert rc == 2, log
    assert got["verdict"] == "error" and "missing" in got["markdown"]


def test_no_step_summary_outside_actions_is_fine(tmp_path):
    rc, log, got = run(tmp_path, _lerobot(tmp_path), summary=False)
    assert rc == 0, log
    assert got["verdict"] == "clean" and not (tmp_path / "summary.md").exists()


def test_the_action_wires_the_script_and_its_outputs():
    spec = (ROOT / "actions/audit-datasets/action.yml").read_text()
    for line in ("datasets:", "required: true", "verdict:", "markdown:", "using: composite",
                 "DATASETS: ${{ inputs.datasets }}", "scripts/action_audit.sh",
                 "value: ${{ steps.audit.outputs.verdict }}",
                 "value: ${{ steps.audit.outputs.markdown }}"):  # fmt: skip
        assert line in spec, line
    assert "pip install" in spec and "/../.." in spec  # installs relia from this repo's root

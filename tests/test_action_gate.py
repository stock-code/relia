"""The GitHub Action's gate step (scripts/action_gate.sh): one path per side as before, or one
per line with globs for per-cell folders; an input error is not reported as a regression."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_report_combine import cell_dir, stress_cells

SCRIPT = Path(__file__).parent.parent / "scripts" / "action_gate.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def run(tmp_path, main, candidate):
    out, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "MAIN": main,
        "CANDIDATE": candidate,
        "ALPHA": "0.05",
        "GITHUB_OUTPUT": str(out),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    p = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=tmp_path, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, out.read_text(), summary.read_text()


def test_one_path_per_side_gates_as_before(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    rc, log, out, summary = run(tmp_path, str(a), str(b))
    assert rc == 0, log
    assert "verdict=pass" in out and "1 cells" in summary


def test_one_path_per_line_with_globs_gates_every_cell(tmp_path):
    stress_cells(tmp_path / "a", "act", drop=(0.88, 0.85))
    stress_cells(tmp_path / "b", "act_v2", drop=(0.88, 0.1))
    rc, log, out, summary = run(
        tmp_path, "a/*/act/episodes.jsonl\n", "b/baseline/act_v2\n b/shift*/act_v2 "
    )
    assert rc == 1, log
    assert "verdict=regressed" in out and "3 cells" in summary


def test_an_input_error_is_an_error_not_a_regression(tmp_path):
    a = stress_cells(tmp_path / "a", "act")
    other = cell_dir(tmp_path / "a", "tilt", "diffusion", "camera_tilt", 0.5, 0.8, 60)
    b = stress_cells(tmp_path / "b", "act_v2")
    main = "\n".join(map(str, [*a, other]))
    rc, log, out, summary = run(tmp_path, main, "\n".join(map(str, b)))
    assert rc == 2, log
    assert "verdict=error" in out and "more than one run" in summary


def test_a_glob_that_matches_nothing_is_an_error(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    rc, log, out, summary = run(tmp_path, str(a), "b/*/act_v2/episodes.jsonl")
    assert rc == 2, log
    assert "verdict=error" in out and "no rows" in summary


def test_the_step_leaves_no_file_in_the_checkout(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    (tmp_path / "gate.txt").write_text("the consumer's own file")
    run(tmp_path, str(a), str(b))
    assert (tmp_path / "gate.txt").read_text() == "the consumer's own file"

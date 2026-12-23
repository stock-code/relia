"""The GitHub Action's gate step (scripts/action_gate.sh): one path per side as before, or one
per line with globs for per-cell folders; an input error is not reported as a regression."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_report_combine import cell_dir, stress_cells

GATE_TABLE = "| Cell | Current | Candidate | Change (family-wise CI) | Verdict |"
SCRIPT = Path(__file__).parent.parent / "scripts" / "action_gate.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def run(tmp_path, main, candidate, metric=None):
    out, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "MAIN": main,
        "CANDIDATE": candidate,
        "ALPHA": "0.05",
        **({"METRIC": metric} if metric is not None else {}),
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
    assert "verdict=pass" in out and "### relia gate: PASS" in summary
    assert summary.count("| baseline |") == 1


def test_one_path_per_line_with_globs_gates_every_cell(tmp_path):
    stress_cells(tmp_path / "a", "act", drop=(0.88, 0.85))
    stress_cells(tmp_path / "b", "act_v2", drop=(0.88, 0.1))
    rc, log, out, summary = run(
        tmp_path, "a/*/act/episodes.jsonl\n", "b/baseline/act_v2\n b/shift*/act_v2 "
    )
    assert rc == 1, log
    assert "verdict=regressed" in out and "hold for all 3 cells at once" in summary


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


def _outputs(text):
    """GITHUB_OUTPUT as a dict: name=value lines and name<<DELIM blocks."""
    got, lines = {}, iter(text.splitlines())
    for line in lines:
        if "<<" in line:
            name, delim = line.split("<<", 1)
            got[name] = "\n".join(iter(lambda: next(lines), delim))
        elif "=" in line:
            name, value = line.split("=", 1)
            got[name] = value
    return got


def test_the_summary_is_a_markdown_table_on_pass_and_regression(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    rc, log, out, summary = run(tmp_path, str(a), str(b))
    assert rc == 0, log
    assert GATE_TABLE in summary and "| Policy |" in summary and "95% interval" in summary
    assert "```" not in summary, "the verdict is a table, not a code dump"
    assert _outputs(out)["markdown"] == summary.rstrip("\n")
    assert "### relia gate: PASS" in log and "| baseline |" in log  # the job log has it too
    stress_cells(tmp_path / "c", "act", drop=(0.88, 0.85))
    stress_cells(tmp_path / "d", "act_v2", drop=(0.88, 0.1))
    rc, log, out, summary = run(tmp_path, "c/*/act/episodes.jsonl", "d/*/act_v2/episodes.jsonl")
    assert rc == 1, log
    assert "### relia gate: REGRESSION" in summary and "| REGRESSION |" in summary
    assert "| act |" in summary and "| act_v2 |" in summary
    assert _outputs(out)["verdict"] == "regressed"


def test_an_error_summary_shows_the_error_and_no_table(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    rc, log, out, summary = run(tmp_path, str(a), "no_such_run")
    assert rc == 2, log
    assert "no rows" in summary and "| Policy |" not in summary and GATE_TABLE not in summary
    assert summary.startswith("### relia gate: error\n") and "```" in summary
    got = _outputs(out)
    assert got["verdict"] == "error" and "no rows" in got["markdown"]


def test_no_step_summary_outside_actions_is_fine(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    env = {**os.environ, "PATH": path, "MAIN": str(a), "CANDIDATE": str(b),
           "GITHUB_OUTPUT": str(tmp_path / "o.txt")}  # fmt: skip
    env.pop("GITHUB_STEP_SUMMARY", None)
    p = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "verdict=pass" in (tmp_path / "o.txt").read_text()


def test_runs_with_one_name_on_both_sides_still_get_their_tables(tmp_path):
    # CI's usual case: main's rows and the PR's rows carry the same run name
    a = cell_dir(tmp_path / "main", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "pr", "baseline", "act", n=200)
    rc, log, _, summary = run(tmp_path, str(a), str(b))
    assert rc == 0, log
    assert "could not build" not in summary
    assert summary.count("| Policy |") == 2 and "Current" in summary and "Candidate" in summary


def _arena(folder, mean, seed, n=64):
    import json
    import random

    rng = random.Random(seed)
    recs = [
        {"job_name": "pick", "env_id": i % 8, "episode_in_env": i // 8, "seed": 7,
         "success": True, "episode_length": 50,
         "progress": {"overall_score": min(1.0, max(0.0, rng.gauss(mean, 0.1)))}}
        for i in range(n)
    ]  # fmt: skip
    f = folder / "pick" / "episode_results.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return folder


def test_metric_score_gates_isaaclab_arena_output_and_its_tables_show_mean_scores(tmp_path):
    a, b = _arena(tmp_path / "base", 0.85, 1), _arena(tmp_path / "cand", 0.6, 2)
    rc, log, out, _ = run(tmp_path, str(a), str(b))
    assert rc == 0 and "verdict=pass" in out, log  # success alone: all succeeded
    rc, log, out, summary = run(tmp_path, str(a), str(b), metric="score")
    assert rc == 1 and "verdict=regressed" in out, log
    assert "| Metric | mean score |" in summary and "| REGRESSION |" in summary
    assert summary.count("| Mean score (baseline) |") == 2  # both sides, on score


def test_an_unknown_metric_is_an_error_not_a_verdict(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=50)
    rc, _, out, summary = run(tmp_path, str(a), str(a), metric="reward")
    assert rc == 2 and "verdict=error" in out
    assert "success or score" in summary and "| Policy |" not in summary


def test_the_summary_is_one_report_under_one_heading(tmp_path):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    _, _, _, summary = run(tmp_path, str(a), str(b))
    heads = [x for x in summary.splitlines() if x.startswith("#")]
    assert heads == ["### relia gate: PASS", "#### Current", "#### Candidate"]
    assert "The change's interval is at 95%" in summary  # one cell: no "all 1 cell"


def test_a_note_about_how_the_runs_pair_reaches_the_summary(tmp_path):
    # lerobot-eval output with no seeds: relia pairs by order and says so on stderr
    import json

    for side in ("a", "b"):
        (tmp_path / side).mkdir()
        ok = [True, False] * 20
        metrics = {"successes": ok, "max_rewards": ok, "sum_rewards": ok}
        got = {"per_task": [{"task_group": "g", "task_id": 0, "metrics": metrics}]}
        (tmp_path / side / "eval_info.json").write_text(json.dumps(got))
    rc, log, _, summary = run(tmp_path, "a", "b")
    assert rc == 0, log
    assert summary.count("- a: lerobot-eval recorded no seeds") == 1 and "note:" not in summary


def test_a_gate_that_dies_without_a_verdict_is_an_error(tmp_path):
    # python exits 1 when it can't even start relia: that is not a measured regression
    fake = tmp_path / "bin" / "relia"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho 'ModuleNotFoundError: numpy' >&2\nexit 1\n")
    fake.chmod(0o755)
    out = tmp_path / "o.txt"
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}",
           "MAIN": "a", "CANDIDATE": "b", "GITHUB_OUTPUT": str(out)}  # fmt: skip
    p = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=tmp_path, capture_output=True, text=True)
    got = _outputs(out.read_text())
    assert p.returncode == 2 and got["verdict"] == "error"
    assert "ModuleNotFoundError" in got["markdown"] and "ModuleNotFoundError" in p.stdout

"""scripts/gate.sh fails when the checkout changes while it runs (a branch switched under a long
sim run made its pass mean nothing). Runs the real script in a scratch repo with a fake `uv`."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

GATE = Path(__file__).parent.parent / "scripts" / "gate.sh"
pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")


def scratch(tmp_path, uv_body):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(GATE, repo / "scripts" / "gate.sh")
    (repo / "a.txt").write_text("one\n")
    # a scratch repo only: no GIT_DIR from a calling hook, no user signing or hooks
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]  # fmt: skip
    subprocess.run([*git, "init", "-q"], check=True, env=clean)
    subprocess.run([*git, "add", "-A"], check=True, env=clean)
    subprocess.run([*git, "commit", "-qm", "init"], check=True, env=clean)
    (repo / "new.txt").write_text("not added yet\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "uv").write_text(f"#!/usr/bin/env bash\n{uv_body}\n")
    (bin_ / "uv").chmod(0o755)
    env = {**clean, "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run(
        ["bash", str(repo / "scripts" / "gate.sh")], env=env, capture_output=True, text=True
    )


def test_a_quiet_checkout_passes(tmp_path):
    p = scratch(tmp_path, "exit 0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "gate: all checks passed" in p.stdout


def test_a_file_changed_during_the_run_fails_the_gate(tmp_path):
    body = 'if [ "$2" = pytest ]; then echo two > a.txt; fi; exit 0'
    p = scratch(tmp_path, body)
    assert p.returncode != 0
    assert "changed while the gate ran" in p.stdout + p.stderr


def test_an_edit_to_a_file_not_yet_added_fails_the_gate(tmp_path):
    body = 'if [ "$2" = pytest ]; then echo edited > new.txt; fi; exit 0'
    p = scratch(tmp_path, body)
    assert p.returncode != 0
    assert "changed while the gate ran" in p.stdout + p.stderr

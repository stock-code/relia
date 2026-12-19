"""scripts/local-ci.sh refuses what it can't vouch for before it starts any container."""

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "local-ci.sh"


def repo(tmp_path: Path, subject: str) -> Path:
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "local-ci.sh")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    subprocess.run([*git[:-2], "init", "-q", str(tmp_path)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", subject], check=True)
    return tmp_path


def local_ci(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root), "DOCKER": str(root / "no-docker")}
    return subprocess.run(
        ["bash", str(root / "scripts" / "local-ci.sh"), *args],
        capture_output=True, text=True, env=env,
    )  # fmt: skip


def test_a_title_squash_merge_would_reject_fails(tmp_path):
    r = local_ci(repo(tmp_path, "ci: fine"), "--title", "Add a thing.")
    assert r.returncode == 1 and "title must look like" in r.stderr


def test_the_title_defaults_to_the_head_subject(tmp_path):
    r = local_ci(repo(tmp_path, "WIP stuff"))
    assert r.returncode == 1 and "WIP stuff" in r.stderr


def test_uncommitted_changes_are_refused(tmp_path):
    root = repo(tmp_path, "ci: fine")
    (root / "new.py").write_text("x = 1\n")
    r = local_ci(root)
    assert r.returncode == 2 and "uncommitted" in r.stderr


def test_a_clean_commit_gets_as_far_as_needing_docker(tmp_path):
    r = local_ci(repo(tmp_path, "ci: fine"))
    assert r.returncode == 2 and "needs docker" in r.stderr


def test_unknown_options_are_bad_usage(tmp_path):
    r = local_ci(repo(tmp_path, "ci: fine"), "--fast")
    assert r.returncode == 2 and "usage" in r.stderr


def test_uncommitted_changes_are_named_even_under_a_wip_subject(tmp_path):
    root = repo(tmp_path, "WIP stuff")
    (root / "new.py").write_text("x = 1\n")
    r = local_ci(root)
    assert r.returncode == 2 and "uncommitted" in r.stderr


def test_editing_the_script_mid_run_cant_change_what_runs(tmp_path):
    # bash reads a script as it runs: an edit during a long --sim run once ended it in a syntax
    # error with exit 0, after the sim gate but before the verdict
    root = repo(tmp_path, "ci: fine")
    script = root / "scripts" / "local-ci.sh"
    fake = tmp_path.parent / f"{tmp_path.name}-docker"
    fake.write_text(
        "#!/bin/bash\n"  # each container step "passes", and pushes the rest of the file along
        f"python3 - <<'PY'\np = {str(script)!r}\ns = open(p).read()\n"
        "open(p, 'w').write('# an edit made while it ran\\n' * 7 + s)\nPY\n"
    )
    fake.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root), "DOCKER": str(fake)}
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "syntax error" not in r.stderr and "all checks passed" in r.stdout

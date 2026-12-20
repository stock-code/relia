"""Workflow triggers. The repo is public: hosted minutes are free, sim runs per PR (ADR-007)."""

from pathlib import Path

ROOT = Path(__file__).parents[1]


def triggers(workflow: str) -> str:
    text = (ROOT / ".github/workflows" / workflow).read_text()
    return text.split("\non:", 1)[1].split("\nconcurrency:", 1)[0]


def test_the_sim_job_runs_on_each_pr_main_weekly_and_by_hand():
    on = triggers("sim.yml")
    assert "pull_request:" in on and "schedule:" in on and "workflow_dispatch:" in on
    assert "branches: [main]" in on.split("push:", 1)[1]  # not also on every branch push
    assert "src/**" not in on  # no path allow-list: the sim tests import the whole package


def test_a_sim_run_on_one_pr_never_cancels_another_prs_run():
    text = (ROOT / ".github/workflows/sim.yml").read_text()
    group = text.split("\nconcurrency:", 1)[1].split("\njobs:", 1)[0]
    assert "github.event.pull_request.number" in group
    assert "github.event_name == 'pull_request'" in group  # main and weekly runs finish


def test_ci_runs_once_per_pr_update_not_also_on_the_branch_push():
    on = triggers("ci.yml")
    assert "pull_request:" in on
    assert "branches: [main]" in on.split("push:", 1)[1]


def test_local_ci_checks_titles_with_the_same_rule_as_ci():
    def rule(path: str) -> str:
        line = next(x for x in (ROOT / path).read_text().splitlines() if "re='" in x)
        return line.strip()

    assert rule(".github/workflows/pr-title.yml") == rule("scripts/local-ci.sh")


def test_the_title_check_reruns_when_a_title_is_edited():
    # A re-run replays the old event, so a fixed title only counts if editing it starts a new run.
    on = triggers("pr-title.yml")
    assert "pull_request:" in on
    for kind in ("opened", "edited", "synchronize", "reopened"):
        assert kind in on, kind
    assert "push" not in on
    assert "pr-title:" not in (ROOT / ".github/workflows/ci.yml").read_text()


def test_a_title_edit_does_not_cancel_a_running_title_check():
    # A cancelled run stays on the PR next to the new one, and ci-green.sh reads it as not green.
    text = (ROOT / ".github/workflows/pr-title.yml").read_text()
    assert "concurrency:" not in text


def _title_check(title: str, author: str) -> int:
    import subprocess

    text = (ROOT / ".github/workflows/pr-title.yml").read_text()
    script = "\n".join(x[10:] for x in text.split("run: |\n", 1)[1].splitlines())
    env = {"TITLE": title, "AUTHOR": author, "PATH": "/usr/bin:/bin"}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode


def test_dependabot_titles_pass_and_everyone_else_keeps_the_rule():
    # Dependabot writes "Bump" with a capital, which failed every one of its PRs (PR #5)
    bump = "build(deps): Bump filelock from 4.2.10 to 4.3.0"
    assert _title_check(bump, "dependabot[bot]") == 0
    assert _title_check(bump, "stock-code") == 1  # the exemption is Dependabot's alone
    assert _title_check("build(deps): Bump x", "dependabot[bot]") == 1  # only its own shape
    assert _title_check("fix(review): take the rows file", "stock-code") == 0
    assert _title_check("Fix stuff.", "stock-code") == 1


def test_ci_tests_the_core_on_python_313_and_314():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert 'python: ["3.13", "3.14"]' in ci
    assert "\n  gate:" in ci  # the required check keeps its name

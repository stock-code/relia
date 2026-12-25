"""The README is the front door: no placeholders, links that resolve, the browser tools linked."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
COMMANDS = (ROOT / "docs/commands.md").read_text(encoding="utf-8")


def test_no_placeholders():
    assert "<this repo>" not in README
    assert "uses: stock-code/relia@main" in README and "uses: stock-code/relia@main" in COMMANDS


def test_links_work_on_pypi_too():
    # PyPI renders this README as the project page and can't resolve relative paths (0.1.4's
    # LICENSE and action.yml links were broken there): link files by their full GitHub URL.
    links = re.findall(r"\]\(([^)]+)\)", README)
    relative = [x for x in links if not re.match(r"(https?:|#)", x)]
    assert not relative, relative
    blob = "https://github.com/stock-code/relia/blob/main/"
    raw = "https://raw.githubusercontent.com/stock-code/relia/main/"
    ours = [x.split("#")[0] for x in links if x.startswith((blob, raw))]
    assert ours, "no links to repo files found"
    missing = [x for x in ours if not (ROOT / x.removeprefix(blob).removeprefix(raw)).exists()]
    assert not missing, missing
    for doc in ("CONTRIBUTING.md", "SECURITY.md", "skills/relia/SKILL.md", "docs/findings.md",
                "docs/real-robot.md", "action.yml", "LICENSE"):  # fmt: skip
        assert f"]({blob}{doc})" in README, doc
    assert f"]({raw}docs/assets/demo-report.png)" in README


def test_browser_tools_and_grouped_commands():
    for url in ("https://reliarobotics.com/check/", "https://reliarobotics.com/calculator/",
                "https://reliarobotics.com/audit/", "https://reliarobotics.com/preflight/",
                "https://reliarobotics.com/transfer/",
                "https://reliarobotics.com/demo/report"):  # fmt: skip
        assert url in README, url
    groups = (
        "Evaluate and stress-test",
        "Compare, rank and gate in CI",
        "Audit datasets and eval commands",
        "Real robot (SO-101)",
        "Verify and review",
    )
    for group in groups:
        assert f"\n## {group}\n" in COMMANDS, group


def test_no_stale_private_repo_comments():
    for f in (".github/workflows/ci.yml", ".github/workflows/sim.yml", "CLAUDE.md"):
        assert "private repo" not in (ROOT / f).read_text(), f


def test_commands_are_written_for_a_pip_install():
    # A PyPI user has no checkout and no uv: commands are bare `relia`, with one note for checkouts.
    assert README.count("uv run relia") <= 1, "write `relia ...`; uv run is for the checkout note"


def test_commands_that_need_no_extra_come_first():
    # The zero-GPU commands (pip install relia-robotics, Python 3.12+) before the [sim] ones.
    order = [COMMANDS.index(f"\n## {g}\n") for g in (
        "Audit datasets and eval commands",
        "Compare, rank and gate in CI",
        "Real robot (SO-101)",
        "Evaluate and stress-test",
    )]  # fmt: skip
    assert order == sorted(order), "core sections first, simulator sections after"


def test_front_door_has_the_pypi_badge_and_a_real_demo_screenshot():
    assert "https://img.shields.io/pypi/v/relia-robotics" in README.split("\n## ")[0]
    shot = ROOT / "docs/assets/demo-report.png"
    assert shot.exists() and shot.stat().st_size < 250_000
    assert shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    top = README[: README.index("## Install")]
    assert "docs/assets/demo-report.png)" in top and "synthetic" in top.lower()


def _part(heading):
    """One heading's text, up to the next heading, on one line."""
    return " ".join(README.split(f"\n{heading}")[1].split("\n#")[0].split())


def _getting_started():
    return README[: README.index("## Documentation")]


def test_the_first_line_says_plainly_what_relia_is():
    first = README.split("\n\n")[2]  # after the title and the badges
    assert "command-line tool" in first and "LeRobot" in first


def test_install_works_on_a_mac_with_homebrew_python():
    # A bare `pip install` into Homebrew's Python is refused (externally managed environment).
    install = README[README.index("## Install") : README.index("## What you can do")]
    assert "uv tool install relia-robotics" in install and "python3 -m venv" in install


def test_getting_started_jobs_cover_the_main_uses_in_plain_order():
    jobs = README[README.index("## What you can do") : README.index("## Documentation")]
    for cmd in ("relia compare", "relia check-eval", "relia check-demos", "relia guard"):
        assert cmd in jobs, cmd
    # The robot job comes last: three jobs need no robot.
    assert jobs.index("relia guard") > jobs.index("relia check-demos")


def test_the_camera_check_installs_with_the_camera_extra():
    jobs = README[README.index("## What you can do") : README.index("## Documentation")]
    assert "--save-ref" in jobs
    assert 'uv tool install "relia-robotics[camera]"' in jobs
    assert "--with opencv-python" not in jobs
    # The README follows the PyPI release, so it names no relia version.
    assert not re.search(r"relia \d+\.\d+", jobs)


def test_the_calibration_placeholder_says_where_the_file_is():
    assert "~/.cache/huggingface/lerobot/calibration/robots/" in _getting_started()


def test_getting_started_has_no_unexplained_jargon_or_long_lines():
    text = _getting_started()
    for word in ("anytime-valid", "family-wise", "near-zero std", "cells", "McNemar"):
        assert word not in text, word
    for block in text.split("```")[1::2]:
        if block.startswith("text"):
            continue  # printed output, quoted as relia prints it
        for line in block.splitlines():
            assert len(line) <= 100, line


def test_the_full_command_list_lives_in_the_docs_and_each_job_links_to_it():
    # Like LeRobot's README: each feature shows one example and links to the reference.
    assert "relia race-eval" not in README and "relia race-eval" in COMMANDS
    jobs = README[README.index("## What you can do") : README.index("## Documentation")]
    for anchor in ("compare-rank-and-gate-in-ci", "audit-datasets-and-eval-commands",
                   "real-robot-so-101", "evaluate-and-stress-test"):  # fmt: skip
        assert f"docs/commands.md#{anchor})" in jobs, anchor
    for heading in ("Compare, rank and gate in CI", "Audit datasets and eval commands",
                    "Real robot (SO-101)", "Evaluate and stress-test"):  # fmt: skip
        assert f"\n## {heading}\n" in COMMANDS, heading


def test_the_commands_page_links_resolve():
    import re

    for link in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", COMMANDS):
        if not re.match(r"[a-z]+:", link):
            assert (ROOT / "docs" / link).exists(), link


def test_report_is_listed_with_the_commands_that_need_no_extra():
    core = COMMANDS[COMMANDS.index("## Compare, rank and gate") : COMMANDS.index("## Real robot")]
    sim = COMMANDS[COMMANDS.index("## Evaluate and stress-test") : COMMANDS.index("## Verify")]
    assert "relia report" in core and "relia report" not in sim


def test_the_module_table_matches_the_folders():
    """CONTRIBUTING's code layout lists every module of every folder, so it can't go stale."""
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    table = contributing[contributing.index("## Code layout") :]
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `(\w+)/` \|.*$", table, re.M)}
    src = ROOT / "src/relia"
    folders = sorted(p.name for p in src.iterdir() if (p / "__init__.py").exists())
    assert sorted(rows) == folders
    for folder in folders:
        for mod in (src / folder).glob("*.py"):
            if mod.name != "__init__.py":
                assert f"`{mod.name}`" in rows[folder], f"{folder}/{mod.name}"
    assert "`core/` and `checks/` import no torch or lerobot" in table  # tests/test_layout.py


def test_the_readme_is_for_users_and_leaves_the_code_layout_to_contributing():
    for dev in ("tests/test_layout.py", "local-ci.sh", "`cli.py`", "| Folder |"):
        assert dev not in README, dev
    assert "/CONTRIBUTING.md)" in README[README.index("## Contribute") :]


def test_front_page_names_every_stack_relia_reads():
    intro = README.split("## Install")[0]
    for name in ("LeRobot", "OpenPI", "GR00T", "lerobot-eval", "inspect-robots",
                 "vla-evaluation-harness", "IsaacLab-Arena"):  # fmt: skip
        assert name in intro, name
    assert "https://reliarobotics.com/audit/" in README
    assert "relia check-server " in README and "relia-robotics[server]" in README
    for flag in ("--stats", "--markdown"):  # what check-server adds, in its own example
        assert flag in README.split("relia check-server ")[1].split("```")[0], flag
    for name in ("vla-evaluation-harness", "IsaacLab-Arena", "lerobot-eval", "inspect-robots"):
        assert name in _part("### 3. Evaluate"), name  # and where the commands are shown
    validate = _part("### 1. Validate")
    assert "norm_stats.json" in validate and "modality.json" in validate


def test_transfer_is_shown_and_says_what_it_has_not_been_tried_on():
    jobs = README[README.index("## What you can do") : README.index("## Documentation")]
    assert "relia transfer --pair old=<old sim results>:<old robot results>" in jobs
    assert "only run on simulator results" in " ".join(jobs.split())


def test_the_newer_checks_are_shown_next_to_the_job_they_belong_to():
    validate = _part("### 1. Validate")
    assert "check-demos <dataset folder> --videos-only" in validate
    # a plain `pip install pyarrow` doesn't reach a relia installed as a uv tool
    assert 'uv tool install "relia-robotics[camera]" --with pyarrow' in validate
    for text in ("--concurrency 4", "--max-boundary-jump", "not yet tried on a real GR00T"):
        assert text in validate, text
    protect = _part("### 2. Protect")
    assert "not yet been tried with a real camera" in protect.split("--sim-ref")[1]
    # on a snapshot of a photo, --sim-ref only turns the light check off: always show the render
    assert "relia guard --ref-image <render> --live-image <camera photo> --sim-ref" in protect


def test_the_browser_tools_come_before_the_install():
    top = README[: README.index("## Install")]
    table = [
        x for x in top.splitlines() if x.startswith("| ") and "https://reliarobotics.com/" in x
    ]
    tools = re.findall(r"https://reliarobotics\.com/(\w+)/\)", "\n".join(table))
    assert tools == ["audit", "preflight", "check", "transfer", "calculator"]


def test_the_jobs_follow_the_workflow_picture():
    jobs = [README.index(f"\n### {n}") for n in ("1. Validate", "2. Protect", "3. Evaluate")]
    assert jobs == sorted(jobs)
    svg = (ROOT / "docs/assets/workflow.svg").read_text()
    raw = "https://raw.githubusercontent.com/stock-code/relia/main/docs/assets/workflow.svg"
    assert raw in README[: README.index("## Install")]
    assert "<title" in svg and "<desc" in svg and "<script" not in svg and len(svg) < 10_000
    from relia.cli import HELP_GROUPS

    known = {c for _, names in HELP_GROUPS for c in names}
    drawn = {
        w for t in re.findall(r"monospace\"[^>]*>([^<]+)<", svg) for w in re.findall(r"[a-z-]+", t)
    }
    assert drawn and drawn <= known, drawn - known


def test_the_readme_stays_short_enough_to_skim():
    prose = re.sub(r"\]\([^)]*\)", "]", README)
    assert len(prose.split()) < 1450, "move detail to docs/commands.md"


def test_hub_numbers_match_the_committed_audits():
    import json

    data = json.loads((ROOT / "docs/hub-checkpoint-audit.json").read_text())
    trap = data["benchmark"]["envs"]["libero"]["runs_with_a_known_trap"]
    assert f"{trap['k']} of {trap['n']} random public LIBERO checkpoints" in README
    hub = json.loads((ROOT / "docs/hub-dataset-audit.json").read_text())["random"]
    std = hub["by_issue"]["impossible_camera_std"]
    assert f"{std['k']} of {std['n']} random public LeRobot datasets" in README
    findings = " ".join((ROOT / "docs/findings.md").read_text().split())
    assert "0.1.8 warned about a state in 46; 33 of those warnings were wrong" in findings
    assert "33 of its 46 warnings" in README


def test_the_install_says_that_extras_go_in_one_command():
    # `uv tool install` replaces the tool's environment: camera, then server, leaves only server.
    install = " ".join(README[README.index("## Install") : README.index("## What you can")].split())
    assert 'uv tool install "relia-robotics[camera,server]"' in install and "replaces" in install

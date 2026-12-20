"""The README is the front door: no placeholders, links that resolve, the browser tools linked."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_no_placeholders():
    assert "<this repo>" not in README
    assert "uses: stock-code/relia@main" in README


def test_relative_links_resolve():
    links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", README)
    local = [x for x in links if not re.match(r"[a-z]+:", x)]
    assert local, "no relative links found"
    missing = [x for x in local if not (ROOT / x).exists()]
    assert not missing, missing
    for doc in ("CONTRIBUTING.md", "SECURITY.md", "skills/relia/SKILL.md", "docs/findings.md",
                "docs/real-robot.md", "action.yml", "LICENSE"):  # fmt: skip
        assert f"]({doc})" in README, doc


def test_browser_tools_and_grouped_commands():
    for url in ("https://reliarobotics.com/check/", "https://reliarobotics.com/calculator/",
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
        assert f"### {group}" in README, group


def test_no_stale_private_repo_comments():
    for f in (".github/workflows/ci.yml", ".github/workflows/sim.yml", "CLAUDE.md"):
        assert "private repo" not in (ROOT / f).read_text(), f


def test_commands_are_written_for_a_pip_install():
    # A PyPI user has no checkout and no uv: commands are bare `relia`, with one note for checkouts.
    assert README.count("uv run relia") <= 1, "write `relia ...`; uv run is for the checkout note"


def test_commands_that_need_no_extra_come_first():
    # The zero-GPU commands (pip install relia-robotics, Python 3.12+) before the [sim] ones.
    order = [README.index(f"### {g}") for g in (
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
    top = README[: README.index("## Quickstart")]
    assert "](docs/assets/demo-report.png)" in top and "synthetic" in top.lower()


def test_quickstart_names_three_jobs_before_the_full_command_list():
    quick = README[README.index("## Quickstart") : README.index("### Audit datasets")]
    for job in ("relia guard --save-ref", "relia check-demos", "relia compare"):
        assert job in quick, job


def test_report_is_listed_with_the_commands_that_need_no_extra():
    core = README[README.index("### Compare, rank and gate") : README.index("### Real robot")]
    sim = README[README.index("### Evaluate and stress-test") : README.index("### Verify")]
    assert "relia report" in core and "relia report" not in sim


def test_the_module_table_matches_the_folders():
    """After the folder layout (core, checks, sim, robot, races), every module is in its row."""
    table = README[README.index("## How it works") : README.index("## Status")]
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `(\w+)/` \|.*$", table, re.M)}
    src = ROOT / "src/relia"
    folders = sorted(p.name for p in src.iterdir() if (p / "__init__.py").exists())
    assert sorted(rows) == folders
    for folder in folders:
        for mod in (src / folder).glob("*.py"):
            if mod.name != "__init__.py":
                assert f"`{mod.name}`" in rows[folder], f"{folder}/{mod.name}"
    assert "`core/` and `checks/` import no torch or lerobot" in table  # tests/test_layout.py

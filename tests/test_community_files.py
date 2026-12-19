"""The files an outside contributor, reporter or security researcher looks for first."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ["SECURITY.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md",
         ".github/ISSUE_TEMPLATE/bug_report.yml", ".github/ISSUE_TEMPLATE/feature_request.yml",
         ".github/ISSUE_TEMPLATE/config.yml"]  # fmt: skip


# Machine-specific home directories: a path under one names a person's own machine.
PERSONAL_PATHS = ("/Users/", "/home/", "C:\\Users\\")


@pytest.mark.parametrize("name", FILES)
def test_file_exists_and_names_no_private_place(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert text.strip()
    for private in PERSONAL_PATHS:
        assert private not in text, (name, private)


LEAKS = ["see /Users/alex/notes.md", "in /home/alex/runs", "C:\\Users\\alex\\x"]


@pytest.mark.parametrize("leak", LEAKS)
def test_personal_path_check_catches_each_os(leak):
    assert any(p in leak for p in PERSONAL_PATHS)


def test_issue_forms_parse():
    yaml = pytest.importorskip("yaml")
    for name in FILES[3:5]:
        form = yaml.safe_load((ROOT / name).read_text())
        assert form["name"] and form["description"] and form["body"], name
        assert all("id" in item or item["type"] == "markdown" for item in form["body"]), name
    cfg = yaml.safe_load((ROOT / FILES[5]).read_text())
    assert cfg["blank_issues_enabled"] is True and cfg["contact_links"]


def test_security_policy_states_the_local_threat_model():
    text = (ROOT / "SECURITY.md").read_text()
    assert "127.0.0.1" in text and "hello@reliarobotics.com" in text and "advisor" in text.lower()


def test_contributing_is_checked_for_real_flags():
    from test_docs_commands import DOCS

    assert ROOT / "CONTRIBUTING.md" in DOCS

"""The release workflow publishes to PyPI with trusted publishing, never a stored token."""

from pathlib import Path

import pytest

WF = Path(__file__).resolve().parents[1] / ".github/workflows/publish.yml"


@pytest.fixture(scope="module")
def wf():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WF.read_text())


def test_runs_only_on_a_published_release(wf):
    on = wf.get("on", wf.get(True))  # PyYAML reads a bare `on:` key as True
    assert on == {"release": {"types": ["published"]}}


def test_default_token_is_read_only(wf):
    assert wf["permissions"] == {"contents": "read"}


def test_only_the_publish_job_can_mint_an_oidc_token(wf):
    jobs = wf["jobs"]
    assert jobs["publish"]["permissions"] == {"id-token": "write"}
    assert all("permissions" not in job for name, job in jobs.items() if name != "publish")
    assert jobs["publish"]["environment"]["name"] == "pypi"
    assert jobs["publish"]["needs"] == "build"


def test_no_stored_pypi_secret():
    text = WF.read_text()
    assert "secrets." not in text and "password" not in text


def test_build_refuses_a_tag_that_is_not_the_package_version(wf):
    steps = " ".join(str(s.get("run", "")) for s in wf["jobs"]["build"]["steps"])
    assert "GITHUB_REF_NAME" in steps and "pyproject.toml" in steps and "exit 1" in steps

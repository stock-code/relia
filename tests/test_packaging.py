"""Package metadata a user or a bug report needs: version, links, classifiers, typing marker."""

import tomllib
import zipfile
from pathlib import Path

import pytest

import relia
from relia.cli import main

ROOT = Path(__file__).resolve().parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_version_matches_pyproject():
    assert relia.__version__ == PROJECT["version"]


def test_cli_prints_its_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"relia {PROJECT['version']}"


def test_metadata_has_authors_keywords_classifiers_and_links():
    assert PROJECT["authors"] == [{"name": "Shubham Gajera"}]
    assert "lerobot" in PROJECT["keywords"]
    # PEP 639: the license expression says MIT; PyPI refuses License :: classifiers next to it
    assert PROJECT["license"] == "MIT"
    assert not [c for c in PROJECT["classifiers"] if c.startswith("License ::")]
    urls = PROJECT["urls"]
    assert urls["Homepage"] == "https://reliarobotics.com"
    assert urls["Repository"] == "https://github.com/stock-code/relia"


def test_typed_marker_ships_in_the_wheel(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("uv"):
        pytest.skip("uv not on PATH")
    assert (ROOT / "src" / "relia" / "py.typed").exists()
    subprocess.run(["uv", "build", "--wheel", "-q", "--out-dir", str(tmp_path)], cwd=ROOT,
                   check=True)  # fmt: skip
    (whl,) = tmp_path.glob("relia_robotics-*.whl")
    assert "relia/py.typed" in zipfile.ZipFile(whl).namelist()


def test_version_is_a_plain_release_number():
    # publish.yml tags must equal v<version>, and PyPI never takes a version twice
    import re

    assert re.fullmatch(r"\d+\.\d+\.\d+", PROJECT["version"])


def test_pypi_name_is_relia_robotics_and_the_command_stays_relia():
    # PyPI refuses "relia" (too similar to an existing project); import and command stay relia
    assert PROJECT["name"] == "relia-robotics"
    assert PROJECT["scripts"] == {"relia": "relia.cli:main"}
    assert (
        "https://pypi.org/project/relia-robotics/"
        in (ROOT / ".github/workflows/publish.yml").read_text()
    )


def test_readme_shows_the_pypi_install():
    assert "pip install relia-robotics" in (ROOT / "README.md").read_text()

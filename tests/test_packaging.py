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


def test_installs_on_python_313_and_314():
    # the core is pure numpy; a <3.13 cap made `pip install relia-robotics` fail on Homebrew python
    from packaging.specifiers import SpecifierSet

    spec = SpecifierSet(PROJECT["requires-python"])
    assert {"3.11"} == {v for v in ("3.11", "3.12", "3.13", "3.14") if v not in spec}
    for v in ("3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {v}" in PROJECT["classifiers"]


def test_agent_skill_names_the_pypi_install():
    assert "uv tool install relia-robotics" in (ROOT / "skills" / "relia" / "SKILL.md").read_text()


def test_python_314_gets_a_numpy_with_wheels():
    # numpy 2.2 has no 3.14 wheel; built from source it returned wrong np.clip results
    from packaging.requirements import Requirement

    py314 = {"python_version": "3.14"}
    on_314 = [
        r
        for r in map(Requirement, PROJECT["dependencies"])
        if r.name == "numpy" and r.marker and r.marker.evaluate(py314)
    ]
    assert on_314 and not on_314[0].specifier.contains("2.2.6")
    assert on_314[0].specifier.contains("2.3.2")

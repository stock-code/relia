"""The repository states its license in three places that must agree: LICENSE, the package
metadata and the README."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_license_file_is_mit_with_owner():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n")
    assert "Copyright (c) 2026 Shubham Gajera" in text
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_package_metadata_declares_mit():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project.get("license") == "MIT"
    assert project.get("license-files") == ["LICENSE"]


def test_readme_links_the_license():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "MIT" in readme and "](https://github.com/stock-code/relia/blob/main/LICENSE)" in readme

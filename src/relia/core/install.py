"""The command that adds an optional library to this relia, for the way it was installed.

`uv tool install` (what the README recommends) gives relia an environment of its own with no pip,
and running it again replaces that environment: the new command must repeat the extras, the added
libraries and the Python it already has, or it takes them away. uv lists them in uv-receipt.toml.
`uvx` builds a new environment for each command line, so there the extra goes on that line."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

NAME = "relia-robotics"
SIM_PYTHON = "3.12"  # lerobot 0.7.0 pins numpy below 2.3, which has no Python 3.14 build


def _direct_url() -> dict:
    """Where this relia was installed from when that is not PyPI (PEP 610), else {}."""
    try:
        got = json.loads(distribution(NAME).read_text("direct_url.json") or "{}")
    except (PackageNotFoundError, OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _source() -> str:
    """` @ git+https://...` or ` @ file://...`, so a hint doesn't swap it for the PyPI version."""
    got = _direct_url()
    url = re.sub(r"(?<=://)[^/@]*@", "", str(got.get("url") or ""))  # never print credentials
    if not url:
        return ""
    vcs = got.get("vcs_info") if isinstance(got.get("vcs_info"), dict) else {}
    rev = f"@{vcs['requested_revision']}" if vcs.get("requested_revision") else ""
    return f" @ {vcs['vcs']}+{url}{rev}" if vcs.get("vcs") else f" @ {url}"


def _receipt() -> dict | None:
    """uv's record of this tool's environment, None when relia is not a uv tool."""
    path = Path(sys.prefix) / "uv-receipt.toml"
    if not path.is_file():
        return None
    try:
        tool = tomllib.loads(path.read_text(encoding="utf-8")).get("tool")
    except (OSError, ValueError):
        return {}
    return tool if isinstance(tool, dict) else {}


def _wanted(name: str, extras: set[str], rest: str) -> str:
    spec = f"{name}[{','.join(sorted(extras))}]{rest}" if extras else f"{name}{rest}"
    return spec if re.fullmatch(r"[\w.-]+", spec) else f'"{spec}"'  # a shell reads [ > and @


def install_hint(extra: str | None = None, lib: str | None = None) -> str:
    """The command to run to get relia's optional EXTRA, or the library LIB."""
    extras, added, pin, python = {extra} if extra else set(), [], "", None
    receipt = _receipt()
    if receipt is None and "archive-v" not in Path(sys.prefix).parent.name:
        return f'pip install "{NAME}[{extra}]"' if extra else f"pip install {lib}"
    listed = (receipt or {}).get("requirements")
    for r in listed if isinstance(listed, list) else []:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str):
            continue
        has = {str(x) for x in r["extras"]} if isinstance(r.get("extras"), list) else set()
        version = str(r.get("specifier") or "")
        if r["name"] == NAME:
            extras, pin = extras | has, version
        elif r["name"] != lib:
            added.append(_wanted(r["name"], has, version))
    if lib:
        added.append(lib)
    if isinstance((receipt or {}).get("python"), str):
        python = receipt["python"]
    if "sim" in extras and sys.version_info >= (3, 14):
        python = SIM_PYTHON
    what = " ".join([_wanted(NAME, extras, _source() or pin), *(f"--with {a}" for a in added),
                     *([f"--python {python}"] if python else [])])  # fmt: skip
    return f"uvx --from {what} relia <command>" if receipt is None else f"uv tool install {what}"

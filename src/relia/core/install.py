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
from urllib.parse import unquote

NAME = "relia-robotics"
SIM_PYTHON = "3.12"  # lerobot 0.7.0 pins numpy below 2.3, which has no Python 3.14 build


def _direct_url() -> dict:
    """Where this relia was installed from when that is not PyPI (PEP 610), else {}."""
    try:
        got = json.loads(distribution(NAME).read_text("direct_url.json") or "{}")
    except (PackageNotFoundError, OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _public(url: str) -> str:
    """URL without the parts that can hold a password or a token: user info, query, fragment."""
    return re.sub(r"(?<=://)[^/@]*@", "", re.split(r"[?#]", url)[0])


def _source() -> str:
    """` @ git+https://...` or ` @ file://...`, so a hint doesn't swap it for the PyPI version."""
    got = _direct_url()
    url = _public(str(got.get("url") or ""))
    if not url:
        return ""
    vcs = got.get("vcs_info") if isinstance(got.get("vcs_info"), dict) else {}
    rev = f"@{vcs['requested_revision']}" if vcs.get("requested_revision") else ""
    return f" @ {vcs['vcs']}+{url}{rev}" if vcs.get("vcs") else f" @ {url}"


def _library(r: dict, extras: set[str]) -> str | None:
    """A library added to the tool, from the source it came from, or None when that can't be
    told: by name alone uv would install whatever PyPI has under that name."""
    name, known = r["name"], {"name", "extras"}
    for key in ("directory", "editable", "path"):
        if isinstance(r.get(key), str) and r.keys() <= known | {key}:
            return _wanted(name, extras, f" @ {Path(r[key]).absolute().as_uri()}")
    if isinstance(r.get("url"), str) and r.keys() <= known | {"url"}:
        return _wanted(name, extras, f" @ {_public(r['url'])}")
    git = r.get("git")
    if isinstance(git, str) and "subdirectory=" not in git and r.keys() <= known | {"git"}:
        rev = re.search(r"[?&](?:rev|tag|branch)=([^&#]+)", git)
        at = f"@{unquote(rev[1])}" if rev else ""
        return _wanted(name, extras, f" @ git+{_public(git)}{at}")
    if r.keys() <= known | {"specifier"}:
        return _wanted(name, extras, str(r.get("specifier") or ""))
    return None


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
    extras, added, unknown, pin, python = {extra} if extra else set(), [], [], "", None
    receipt = _receipt()
    if receipt is None and "archive-v" not in Path(sys.prefix).parent.name:
        return f'pip install "{NAME}[{extra}]"' if extra else f"pip install {lib}"
    listed = (receipt or {}).get("requirements")
    for r in listed if isinstance(listed, list) else []:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str):
            continue
        has = {str(x) for x in r["extras"]} if isinstance(r.get("extras"), list) else set()
        if r["name"] == NAME:
            extras, pin = extras | has, str(r.get("specifier") or "")
        elif r["name"] != lib:
            spec = _library(r, has)
            (added if spec else unknown).append(spec or r["name"])
    if lib:
        added.append(lib)
    if isinstance((receipt or {}).get("python"), str):
        python = receipt["python"]
    if "sim" in extras and sys.version_info >= (3, 14):
        python = SIM_PYTHON
    what = " ".join([_wanted(NAME, extras, _source() or pin), *(f"--with {a}" for a in added),
                     *([f"--python {python}"] if python else [])])  # fmt: skip
    if receipt is None:
        return f"uvx --from {what} relia <command>"
    left = f" (add your own --with for {', '.join(unknown)}, or it is removed)" if unknown else ""
    return f"uv tool install {what}{left}"

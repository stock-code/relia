"""Tester: the package folders keep their promises.

core/ is the numpy-only heart (stats, taxonomy, rows, reports): it imports nothing from the
folders that drive simulators, robots or races, at the top of a file or inside a function.
checks/ never reaches into the robot driver or the races. And the flat paths every release up
to 0.1.4 used (relia.stats, relia.preflight, ...) still import, as the same module object."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import relia

SRC = Path(relia.__file__).parent
FOLDERS = ("core", "checks", "sim", "robot", "races")


def _relia_imports(path: Path) -> set[str]:
    """Every relia.<folder> named by an import anywhere in the file, functions included."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        mods = []
        if isinstance(n, ast.ImportFrom) and n.module:
            mods = [n.module] + [f"{n.module}.{a.name}" for a in n.names]
        elif isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        for m in mods:
            parts = m.split(".")
            if parts[0] == "relia" and len(parts) > 1:
                out.add(parts[1])
    return out


@pytest.mark.parametrize(
    "folder, forbidden",
    [("core", {"checks", "sim", "robot", "races", "cli"}), ("checks", {"robot", "races", "cli"})],
)
def test_a_folder_imports_nothing_above_it(folder, forbidden):
    bad = {
        f"{p.relative_to(SRC)}: relia.{f}"
        for p in sorted((SRC / folder).rglob("*.py"))
        for f in _relia_imports(p) & forbidden
    }
    assert not bad, f"{folder}/ must not import {sorted(forbidden)}: {sorted(bad)}"


def test_every_module_lives_in_a_folder():
    loose = {p.name for p in SRC.glob("*.py")} - {"__init__.py", "__main__.py", "cli.py"}
    assert not loose, f"put {sorted(loose)} in one of {FOLDERS} (and add it to relia._MOVED)"


def test_the_old_flat_paths_are_the_same_modules():
    for old, new in relia._OLD.items():
        assert importlib.import_module(old) is importlib.import_module(new), old
    moved = {f"relia.{g}.{p.stem}" for g in FOLDERS for p in (SRC / g).glob("[!_]*.py")}
    assert moved == set(relia._OLD.values()), "relia._MOVED is out of date with the folders"


def test_importing_core_and_checks_loads_no_heavy_library():
    mods = [f"relia.{g}.{p.stem}" for g in ("core", "checks") for p in (SRC / g).glob("[!_]*.py")]
    code = (
        f"import importlib, sys; [importlib.import_module(m) for m in {mods!r}]; "
        "heavy = [m for m in ('torch', 'lerobot', 'mujoco', 'gymnasium', 'cv2', 'PIL') "
        "if m in sys.modules]; print(heavy); sys.exit(1 if heavy else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

"""Every key a command records in a row's setup is classified in setup.py, on purpose.

A key that only measures (it never changes how the run executes) must be in NOT_SETUP, or
verify, compare and resumed sessions report it as a setup change. A key that does change the
run belongs in SETUP_KEYS. A new key in neither set fails here, so the choice is made when the
key is added, not found later in a false warning."""

import ast
from pathlib import Path

from relia.core import setup
from relia.races import real

SRC = Path(__file__).resolve().parents[1] / "src" / "relia"


def _names(value) -> set[str]:
    """Variable names an expression hands over as a row's setup: `made_by`, `dict(made_by)`,
    `made_by or {}`, `made_by | {...}`."""
    if isinstance(value, ast.Name):
        return {value.id}
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict":
        return set().union(*(_names(a) for a in value.args))
    if isinstance(value, ast.BoolOp):
        return set().union(*(_names(v) for v in value.values))
    if isinstance(value, ast.BinOp):
        return _names(value.left) | _names(value.right)
    return set()


def _setup_args(tree):
    """What each call in a file passes as `setup=`: the names it hands over, and its inline
    dict literals (`Episode(..., setup={...})`)."""
    names, inline = {"made_by"}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg == "setup":
                    names |= _names(kw.value)
                    inline += [k for d in _top_dicts(kw.value) for k in d.keys]
                    if isinstance(kw.value, ast.Call):
                        inline += [k for a in kw.value.args for d in _top_dicts(a) for k in d.keys]
    return names, inline


def _top_dicts(value):
    """Dict literals joined at the top of an expression (`a | {...} | {...}`), not nested ones."""
    if isinstance(value, ast.BinOp):
        yield from _top_dicts(value.left)
        yield from _top_dicts(value.right)
    elif isinstance(value, ast.Dict):
        yield value


def _recorded_keys() -> dict[str, str]:
    """Keys written into a row's setup anywhere in relia, with the file that writes each: inline
    in `setup={...}`, or into a variable passed as `setup=` (and `made_by`) by assignment, `|=`,
    `name[key] = ...`, `name.update({...})` or `.setdefault(key, ...)`."""
    keys: dict[str, str] = {}
    for f in sorted(SRC.rglob("*.py")):
        tree = ast.parse(f.read_text())
        tracked, inline = _setup_args(tree)

        def _is_made_by(node, tracked=tracked) -> bool:
            return isinstance(node, ast.Name) and node.id in tracked

        for k in inline:
            if isinstance(k, ast.Constant):
                keys.setdefault(k.value, f.name)
        for n in ast.walk(tree):
            found = []
            if isinstance(n, ast.Assign | ast.AugAssign):
                for target in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(target, ast.Subscript) and _is_made_by(target.value):
                        found.append(target.slice)
                    if _is_made_by(target):
                        found += [k for d in _top_dicts(n.value) for k in d.keys]
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and _is_made_by(n.func.value)
                and n.args
            ):
                if n.func.attr == "update":
                    found += [k for d in _top_dicts(n.args[0]) for k in d.keys]
                elif n.func.attr == "setdefault":
                    found.append(n.args[0])
            for k in found:
                if isinstance(k, ast.Constant):
                    keys.setdefault(k.value, f.name)
    for k in setup.collect("cpu", 1) | real.SEEDING:
        keys.setdefault(k, "setup.collect / real.SEEDING")
    return keys


def test_the_scan_finds_the_keys_commands_record():
    keys = _recorded_keys()
    assert {"envelope_demos", "view", "robot", "sim_size", "torch", "stress_seed"} <= set(keys)
    # rows built with an inline `setup={...}` or a local dict not named made_by count too
    assert keys["eval_id"] == "importer.py" and keys["harness_version"] == "importer.py"


def test_every_recorded_setup_key_is_classified():
    unclassified = {
        k: f for k, f in _recorded_keys().items() if k not in setup.SETUP_KEYS | setup.NOT_SETUP
    }
    assert not unclassified, (
        f"classify these setup keys in src/relia/core/setup.py: {unclassified}. "
        "SETUP_KEYS if a change to it changes how the run executes; MEASURED_KEYS if it only "
        "measures; POLICY_KEYS if it is part of the policy under test"
    )
    assert not setup.SETUP_KEYS & setup.NOT_SETUP
    stale = setup.SETUP_KEYS - set(_recorded_keys())
    assert not stale, f"SETUP_KEYS lists keys no command records any more: {sorted(stale)}"

"""Core CI installs numpy and the dev group only. A test that imports a module from an extra
(Pillow, OpenCV, torch, lerobot, MuJoCo, ...) passes locally, where every extra is installed, and
fails in core CI. This happened twice (cv2 on 27 Nov, PIL on 7 Dec), so every such import must sit
behind `pytest.importorskip` above it in the same function or file, inside `try ... except
ImportError`, or in a file skipped unless RELIA_SIM_TESTS is set (the sim test files)."""

import ast
from pathlib import Path

HEAVY = {
    "cv2", "PIL", "torch", "torchvision", "lerobot", "mujoco", "gym_aloha", "gym_pusht",
    "imageio", "av", "pandas", "scipy", "datasets", "transformers", "huggingface_hub",
}  # fmt: skip
TESTS = Path(__file__).parent


def _top(name: str) -> str:
    return name.split(".")[0]


def _skipped(node: ast.AST) -> dict[str, int]:
    """Top-level modules named in `pytest.importorskip("...")` calls inside `node`, with the
    first line each is skipped on (an import above that line isn't guarded)."""
    out: dict[str, int] = {}
    for n in ast.walk(node):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "importorskip"
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and isinstance(n.args[0].value, str)
        ):
            top = _top(n.args[0].value)
            out[top] = min(out.get(top, n.lineno), n.lineno)
    return out


def _catches_import_error(node: ast.Try) -> bool:
    names = []
    for h in node.handlers:
        t = h.type
        for e in t.elts if isinstance(t, ast.Tuple) else [t]:
            names.append(getattr(e, "id", ""))
    return bool({"ImportError", "ModuleNotFoundError"} & set(names))


def unguarded(source: str) -> list[str]:
    """`line: module` for each heavy import that core CI would fail on."""
    tree = ast.parse(source)
    sim_only = any(
        isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)
        and "RELIA_SIM_TESTS" in ast.unparse(n.value)
        for n in tree.body
    )  # the sim files: skipped unless the simulators are installed
    if sim_only:
        return []
    module_skips: dict[str, int] = {}
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for k, v in _skipped(n).items():
                module_skips[k] = min(module_skips.get(k, v), v)
    bad = []

    def visit(node, skips, caught):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = dict(skips)
                for k, v in _skipped(child).items():
                    inner[k] = min(inner.get(k, v), v)
                visit(child, inner, False)
                continue
            if isinstance(child, ast.Try) and _catches_import_error(child):
                for stmt in child.body:
                    visit(ast.Module(body=[stmt], type_ignores=[]), skips, True)
                for part in (child.handlers, child.orelse, child.finalbody):
                    for stmt in part:
                        visit(ast.Module(body=[stmt], type_ignores=[]), skips, caught)
                continue
            names = []
            if isinstance(child, ast.Import):
                names = [a.name for a in child.names]
            elif isinstance(child, ast.ImportFrom) and child.module and child.level == 0:
                names = [child.module]
            for name in names:
                top = _top(name)
                if top in HEAVY and not caught and not skips.get(top, 10**9) < child.lineno:
                    bad.append(f"{child.lineno}: {name}")
            visit(child, skips, caught)

    visit(tree, module_skips, False)
    return bad


def test_no_test_imports_an_extra_without_a_skip():
    found = {
        str(p.relative_to(TESTS)): unguarded(p.read_text()) for p in sorted(TESTS.rglob("*.py"))
    }
    assert {k: v for k, v in found.items() if v} == {}


def test_an_unguarded_import_in_a_test_is_found():
    src = "def test_x():\n    from PIL import Image\n"
    assert unguarded(src) == ["2: PIL"]


def test_a_skip_in_the_same_function_or_file_guards_it():
    assert (
        unguarded("def t():\n    pytest.importorskip('PIL.Image')\n    from PIL import Image\n")
        == []
    )
    assert unguarded("cv2 = pytest.importorskip('cv2')\ndef t():\n    import cv2\n") == []
    sim = "pytestmark = skipif(os.environ.get('RELIA_SIM_TESTS') != '1')\nimport lerobot\n"
    assert unguarded(sim) == []
    try_ = (
        "def t():\n    try:\n        import cv2\n    except ImportError:\n        pytest.skip()\n"
    )
    assert unguarded(try_) == []


def test_a_pytestmark_that_runs_in_core_ci_does_not_guard_it():
    assert unguarded("pytestmark = skipif(not shutil.which('git'))\nimport lerobot\n") == [
        "2: lerobot"
    ]


def test_a_skip_after_the_import_does_not_guard_it():
    src = "def t():\n    from PIL import Image\n    pytest.importorskip('PIL')\n"
    assert unguarded(src) == ["2: PIL"]


def test_a_skip_for_another_module_does_not_guard_it():
    src = "def t():\n    pytest.importorskip('cv2')\n    from PIL import Image\n"
    assert unguarded(src) == ["3: PIL"]

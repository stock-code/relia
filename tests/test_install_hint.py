"""Install hints name a command that works for the way relia was installed. The README recommends
`uv tool install`, whose environment has no pip, and a second `uv tool install` replaces the first
one's extras, so the hint has to carry them over (relia#180)."""

import json
import re
from pathlib import Path

import pytest

from relia.core import install

SRC = Path(__file__).resolve().parents[1] / "src/relia"


def _env(monkeypatch, tmp_path, receipt=None, direct=None, prefix=None, version=(3, 12)):
    prefix = tmp_path / (prefix or "venv")
    prefix.mkdir(parents=True)
    if receipt is not None:
        (prefix / "uv-receipt.toml").write_text(receipt)
    monkeypatch.setattr(install.sys, "prefix", str(prefix))
    monkeypatch.setattr(install.sys, "version_info", version)
    monkeypatch.setattr(install, "_direct_url", lambda: direct or {})


def _receipt(relia='{ name = "relia-robotics" }', others="", more=""):
    return f"[tool]\nrequirements = [{relia}{others}]\n{more}entrypoints = []\n"


def test_pip_installs_keep_the_pip_command(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    assert install.install_hint("camera") == 'pip install "relia-robotics[camera]"'
    assert install.install_hint(lib="pyarrow") == "pip install pyarrow"


def test_a_uv_tool_gets_uv_tool_install(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, _receipt())
    assert install.install_hint("server") == 'uv tool install "relia-robotics[server]"'
    assert install.install_hint(lib="pyarrow") == "uv tool install relia-robotics --with pyarrow"


def test_a_uv_tool_keeps_what_it_already_has(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, _receipt(
        '{ name = "relia-robotics", extras = ["camera"], specifier = "==0.1.9" }',
        ', { name = "pyarrow" }, { name = "scipy", specifier = ">=1.10" }',
        'python = "3.13"\n'))  # fmt: skip
    want = ('uv tool install "relia-robotics[camera,server]==0.1.9" --with pyarrow '
            '--with "scipy>=1.10" --python 3.13')  # fmt: skip
    assert install.install_hint("server") == want
    # already there: named once
    assert install.install_hint(lib="pyarrow").count("pyarrow") == 1
    assert install.install_hint("camera").count("camera") == 1


def test_a_version_from_git_or_a_folder_stays_from_there(monkeypatch, tmp_path):
    git = {"url": "https://user:secret@github.com/stock-code/relia",
           "vcs_info": {"vcs": "git", "requested_revision": "main"}}  # fmt: skip
    relia = '{ name = "relia-robotics", git = "https://github.com/stock-code/relia?rev=main" }'
    _env(monkeypatch, tmp_path, _receipt(relia), git)
    said = install.install_hint("camera")
    assert said == ('uv tool install "relia-robotics[camera] @ '
                    'git+https://github.com/stock-code/relia@main"')  # fmt: skip
    _env(monkeypatch, tmp_path, direct={"url": "file:///src/relia", "dir_info": {}},
         prefix="cache/uv/archive-v0/x")  # fmt: skip
    assert install.install_hint("camera") == (
        'uvx --from "relia-robotics[camera] @ file:///src/relia" relia <command>')  # fmt: skip


def test_an_added_library_keeps_its_own_source(monkeypatch, tmp_path):
    # by name alone, uv would install whatever PyPI has under that name
    _env(monkeypatch, tmp_path, _receipt(others="".join(f", {x}" for x in (
        '{ name = "aa", directory = "/src/a b" }',
        '{ name = "bb", editable = "/src/bb" }',
        '{ name = "cc", git = "https://user:secret@host/cc?rev=v1", extras = ["x"] }',
        '{ name = "dd", url = "https://host/dd-1-py3-none-any.whl?token=secret" }',
    ))))  # fmt: skip
    said = install.install_hint("server")
    assert said == ('uv tool install "relia-robotics[server]" --with "aa @ file:///src/a%20b" '
                    '--with "bb @ file:///src/bb" --with "cc[x] @ git+https://host/cc@v1" '
                    '--with "dd @ https://host/dd-1-py3-none-any.whl"')  # fmt: skip


@pytest.mark.parametrize("source", ['index = "https://private.example/simple"',
                                    'git = "https://host/mono?subdirectory=driver"'])  # fmt: skip
def test_a_library_from_an_unknown_source_is_left_to_the_user(monkeypatch, tmp_path, source):
    lib = f', {{ name = "robot-driver", {source} }}'
    _env(monkeypatch, tmp_path, _receipt(others=lib))
    said = install.install_hint("server")
    assert "--with robot-driver" not in said
    assert said == ('uv tool install "relia-robotics[server]" '
                    "(add your own --with for robot-driver, or it is removed)")  # fmt: skip


@pytest.mark.parametrize("url", ["https://host/relia.whl?token=secret",
                                 "https://user:secret@host/relia.whl#secret"])  # fmt: skip
def test_no_part_of_a_url_that_can_hold_a_token_is_printed(monkeypatch, tmp_path, url):
    _env(monkeypatch, tmp_path, _receipt(), {"url": url, "archive_info": {}})
    said = install.install_hint("server")
    assert "secret" not in said and "@ https://host/relia.whl" in said


def test_uvx_gets_uvx(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, prefix="cache/uv/archive-v0/CC7Zw")
    assert install.install_hint("server") == 'uvx --from "relia-robotics[server]" relia <command>'
    assert install.install_hint(lib="pyarrow") == (
        'uvx --from relia-robotics --with pyarrow relia <command>')  # fmt: skip


def test_the_simulators_get_a_python_they_run_on(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, _receipt(more='python = "3.14"\n'), version=(3, 14))
    assert install.install_hint("sim") == 'uv tool install "relia-robotics[sim]" --python 3.12'
    assert install.install_hint("camera").endswith("--python 3.14")


@pytest.mark.parametrize("bad", ["", "not toml [", "[tool]\nrequirements = 3\n",
                                 "[tool]\nrequirements = [1, {}, {name = 2}]\n"])  # fmt: skip
def test_an_unreadable_receipt_still_gives_a_command(monkeypatch, tmp_path, bad):
    _env(monkeypatch, tmp_path, bad)
    assert install.install_hint("server") == 'uv tool install "relia-robotics[server]"'


def test_direct_url_reads_this_install():
    assert isinstance(install._direct_url(), dict)
    assert json.dumps(install._direct_url())


def test_every_hint_comes_from_one_place():
    by_hand = [f"{p.relative_to(SRC)}: {m}" for p in SRC.rglob("*.py") if p.name != "install.py"
               for m in re.findall(r"(?:pip|uv tool) install [^\n]*", p.read_text())]  # fmt: skip
    assert not by_hand, by_hand

"""Bad input and a missing optional extra exit 2 with one clean line: no traceback."""

import json

import pytest
from test_report import make_run

from relia import cli
from relia.cli import main


def _clean(capsys, code, *, json_out=False):
    out, err = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in err + out
    if json_out:
        assert json.loads(out)["verdict"] == "error"
    else:
        assert "relia" in err
    return out + err


@pytest.fixture
def rows(tmp_path):
    good, _ = make_run(tmp_path, "good", 0.8, [])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    schema = tmp_path / "schema.jsonl"
    schema.write_text('{"foo": 1}\n')
    listrow = tmp_path / "list.jsonl"
    listrow.write_text("[1, 2]\n")
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n")
    return {"good": good, "missing": tmp_path / "nope.jsonl", "empty": empty,
            "schema": schema, "list": listrow, "broken": broken}  # fmt: skip


@pytest.mark.parametrize("bad", ["missing", "empty", "schema", "list", "broken"])
@pytest.mark.parametrize("as_json", [False, True])
def test_compare_with_bad_rows(rows, capsys, bad, as_json):
    argv = ["compare", str(rows[bad]), str(rows["good"])] + (["--json"] if as_json else [])
    text = _clean(capsys, main(argv), json_out=as_json)
    if bad in ("schema", "list", "broken"):
        assert f"{rows[bad].name}:1" in text  # says which file and line


@pytest.mark.parametrize("bad", ["missing", "empty", "schema"])
def test_report_with_bad_rows(rows, tmp_path, capsys, bad):
    _clean(capsys, main(["report", str(rows[bad]), "--out", str(tmp_path / "r.html")]))


@pytest.mark.parametrize("pub", ["good=80%", "good", "good=1.5", "=0.8"])
def test_report_with_a_bad_published_rate(rows, tmp_path, capsys, pub):
    code = main(
        ["report", str(rows["good"]), "--out", str(tmp_path / "r.html"), "--published", pub]
    )
    assert "name=rate" in _clean(capsys, code)


def test_review_of_a_missing_folder(tmp_path, capsys):
    _clean(capsys, main(["review", str(tmp_path / "nope_dir")]))


@pytest.mark.parametrize("alpha", ["1.5", "0", "-0.1", "1"])
@pytest.mark.parametrize("as_json", [False, True])
def test_gate_refuses_an_alpha_outside_0_1(rows, capsys, alpha, as_json):
    g = str(rows["good"])
    argv = ["gate", g, g, "--alpha", alpha] + (["--json"] if as_json else [])
    _clean(capsys, main(argv), json_out=as_json)


FAKE = "relia_test_sim_pkg"  # never installed, so this runs the same with or without lerobot


@pytest.fixture(autouse=True)
def _fake_sim_module(monkeypatch):
    monkeypatch.setattr(cli, "SIM_MODULES", cli.SIM_MODULES | {FAKE})


def _no_lerobot(*a, **k):
    raise ModuleNotFoundError(f"No module named '{FAKE}'", name=FAKE)


def test_a_missing_sim_extra_says_how_to_install_it(capsys, monkeypatch):
    monkeypatch.setattr(cli, "cmd_check", _no_lerobot)
    code = main(["check", "--policy", "p", "--env", "pusht", "--task", "PushT-v0"])
    assert 'pip install "relia-robotics[sim]"' in _clean(capsys, code)


def test_a_missing_sim_extra_leaves_no_empty_out_folder(tmp_path, capsys, monkeypatch):
    out = tmp_path / "runs" / "act"

    def make_then_fail(args):
        out.mkdir(parents=True)
        _no_lerobot()

    monkeypatch.setattr(cli, "cmd_run", make_then_fail)
    argv = ["run", "--policy", "p", "--env", "pusht", "--task", "PushT-v0", "--name", "a"]
    _clean(capsys, main([*argv, "--out", str(out)]))
    assert not out.exists()


def test_a_real_bug_still_shows_its_traceback(capsys, monkeypatch):
    def boom(args):
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(cli, "cmd_check", boom)
    assert main(["check", "--policy", "p", "--env", "pusht", "--task", "PushT-v0"]) == 2
    assert "Traceback" in capsys.readouterr().err


def test_a_missing_submodule_of_an_installed_package_keeps_its_traceback(capsys, monkeypatch):
    # numpy is installed: a missing numpy.x is a version problem, not a missing extra
    monkeypatch.setattr(cli, "SIM_MODULES", cli.SIM_MODULES | {"numpy"})  # numpy is installed

    def gone(args):
        raise ModuleNotFoundError("No module named 'numpy.nope'", name="numpy.nope")

    monkeypatch.setattr(cli, "cmd_check", gone)
    assert main(["check", "--policy", "p", "--env", "pusht", "--task", "PushT-v0"]) == 2
    err = capsys.readouterr().err
    assert "Traceback" in err and "relia-robotics[sim]" not in err

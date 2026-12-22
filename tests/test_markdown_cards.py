"""Tester: --markdown on check-demos, check-server and guard prints a paste-ready card (for a PR,
an issue or a Hub card) with the same exit codes as the plain and --json outputs, refuses
--json alongside it, and never prints the server token."""

import json

import pytest
from test_check_demos_cli import install
from test_demos_stats import _meta, _stat, _write
from test_guard import _cals
from test_guard_server import serve  # noqa: F401  (fixture)
from test_server_check import _good

from relia.cli import main


def _card(capsys, *argv):
    code = main([*argv, "--markdown"])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("cmd", [
    ["check-demos", "x", "--stats-only"], ["check-server", "http://127.0.0.1:9/act"],
    ["guard", "--calibration", "c.json"],
])  # fmt: skip
def test_json_and_markdown_together_exit_2(capsys, cmd):
    assert main([*cmd, "--json", "--markdown"]) == 2
    assert "pick one" in capsys.readouterr().err


def test_stats_only_card_clean_and_with_a_trap(tmp_path, capsys):
    info, stats = _meta()
    code, out, _ = _card(capsys, "check-demos", _write(tmp_path / "a", info, stats), "--stats-only")
    assert code == 0 and out.startswith("### relia check-demos")
    assert "PASS" in out and "| Format | lerobot |" in out
    stats["action"] = _stat([10.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    code, out, _ = _card(capsys, "check-demos", _write(tmp_path / "b", info, stats), "--stats-only")
    assert code == 1 and "FAIL" in out and "- " in out


def test_stats_only_bad_input_is_a_plain_error(tmp_path, capsys):
    code, out, err = _card(capsys, "check-demos", str(tmp_path / "nope"), "--stats-only")
    assert code == 2 and out == "" and err.startswith("relia: ")


def test_full_check_demos_card(monkeypatch, capsys):
    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    code_plain = main(["check-demos", "owner/name"])
    capsys.readouterr()
    code, out, _ = _card(capsys, "check-demos", "owner/name")
    assert code == code_plain
    assert "| Demos | 8 |" in out and "| Camera | front |" in out
    assert "a.pos" in out and "95%" in out


def test_server_card(serve, capsys):  # noqa: F811
    url = serve(_good)
    code, out, _ = _card(capsys, "check-server", url + "?key=abc", "--n", "4", "--fps", "30",
                         "--chunk-size", "50")  # fmt: skip
    assert code == 0 and out.startswith("### relia check-server: PASS")
    assert "p95" in out and "1666.7 ms" in out and "[4, 6]" in out
    assert "key=abc" not in out  # a query string can carry a secret


def test_server_card_failure_keeps_exit_1(serve, capsys):  # noqa: F811
    url = serve(lambda obs, i: (200, {"actions": [[0.5] * 6] * 4}))
    code, out, _ = _card(capsys, "check-server", url, "--n", "4")
    assert code == 1 and "FAIL" in out and "same actions" in out


def test_server_card_never_prints_the_token(serve, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RELIA_SERVER_TOKEN", "s3cret-token-value")
    url = serve(_good)
    code, out, err = _card(capsys, "check-server", url, "--n", "3")
    assert code == 0 and "s3cret-token-value" not in out + err


def test_unreachable_server_is_a_plain_error(capsys):
    code, out, err = _card(capsys, "check-server", "http://127.0.0.1:9/act", "--timeout", "0.5")
    assert code == 2 and out == "" and err.startswith("relia: ")


def test_guard_gate_card(tmp_path, capsys):
    ok, bad = _cals(tmp_path)
    code, out, _ = _card(capsys, "guard", "--calibration", ok, "--calibration-ref", ok)
    assert code == 0 and out.startswith("### relia guard: PASS") and "- [x] **calibration**" in out
    code, out, _ = _card(capsys, "guard", "--calibration", bad, "--calibration-ref", ok)
    assert code == 1 and "BLOCKED" in out and "- [ ] **calibration**" in out
    assert "  ```text\n" in out and "shoulder_lift" in out


def test_guard_markdown_refuses_a_command_and_save_ref(tmp_path, capsys):
    ok, _ = _cals(tmp_path)
    assert main(["guard", "--calibration", ok, "--calibration-ref", ok, "--markdown", "--",
                 "true"]) == 2  # fmt: skip
    assert main(["guard", "--save-ref", str(tmp_path / "s"), "--calibration", ok,
                 "--markdown"]) == 2  # fmt: skip
    assert not (tmp_path / "s").exists()


def test_cells_escape_pipes():
    from relia.core.cards import cell

    assert cell("a|b\nc") == "a\\|b c"


def test_card_payloads_match_json(tmp_path, capsys):
    info, stats = _meta()
    root = _write(tmp_path, info, stats)
    main(["check-demos", root, "--stats-only", "--json"])
    payload = json.loads(capsys.readouterr().out)
    from relia.core.cards import demos_card

    assert demos_card(payload, 0) == _card(capsys, "check-demos", root, "--stats-only")[1].rstrip(
        "\n"
    )


@pytest.mark.parametrize("boom", [OSError("disk gone"), RuntimeError("bug"), "stray"])
def test_a_crash_under_markdown_is_a_plain_error(monkeypatch, capsys, tmp_path, boom):
    import relia.cli

    def broken(args, bad_input):
        if boom == "stray":
            print("Resolving data files: 100%")  # not JSON: no card can be drawn from it
            return 0
        raise boom

    monkeypatch.setattr(relia.cli, "_check_demo_stats", broken)
    code, out, err = _card(capsys, "check-demos", str(tmp_path), "--stats-only")
    assert code == 2 and out == "" and "relia" in err and '"verdict"' not in err

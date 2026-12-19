"""A crash is never exit 1: scripts read exit 1 as a measured result (a regression, a finding).
Twice in one night a library's own exception class (csv.Error, lerobot's CompatibilityError)
escaped a command's bad-input handling and exited 1 with a traceback."""

import json

from relia import cli


def _boom(args):
    raise RuntimeError("boom")


def test_an_uncaught_exception_exits_2_with_the_traceback_on_stderr(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cmd_relabel", _boom)
    assert cli.main(["relabel", "x.jsonl"]) == 2
    err = capsys.readouterr().err
    assert "relia relabel crashed: RuntimeError: boom" in err and "Traceback" in err


def test_an_uncaught_exception_under_json_is_a_json_error(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cmd_check_demos", _boom)
    assert cli.main(["check-demos", "owner/name", "--json"]) == 2
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "error" and d["exit_code"] == 2 and "boom" in d["error"]


def test_a_long_crash_message_keeps_its_first_line_in_the_summary(monkeypatch, capsys):
    def essay(args):
        raise RuntimeError("\nfirst line\n\nsecond paragraph")

    monkeypatch.setattr(cli, "cmd_check_demos", essay)
    assert cli.main(["check-demos", "owner/name", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"].endswith("RuntimeError: first line")

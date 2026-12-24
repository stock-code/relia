"""Tester: relia guard --server checks a remote policy server (as check-server) before the
session starts, and blocks the command when the server would stall or break the run."""

import json
import socket
import time

import pytest
from test_guard import _cals, _child
from test_server_check import _good, _http_server

from relia.checks import server_check
from relia.cli import main


@pytest.fixture
def serve():
    started = []

    def start(behave):
        srv, url = _http_server(behave)
        started.append(srv)
        return url

    yield start
    for srv in started:
        srv.shutdown()


def _guard_json(capsys, *argv):
    code = main(["guard", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_a_healthy_server_lets_the_command_start(serve, capsys, tmp_path):
    mark, cmd = _child(tmp_path)
    url = serve(_good)
    code = main(["guard", "--server", url, "--server-n", "4", "--fps", "30",
                 "--chunk-size", "50", *cmd])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and mark.exists(), out
    assert "server: ok" in out and "p95" in out and "deadline: 1666.7 ms" in out


@pytest.mark.parametrize("bad", ["slow", "nan", "frozen"])
def test_a_failing_server_blocks_the_command(serve, capsys, tmp_path, bad):
    def behave(obs, i):
        if bad == "slow":
            time.sleep(0.06)
        status, body = _good(obs, i)
        if bad == "nan":
            body["actions"][1][2] = float("nan")
        if bad == "frozen":
            body = {"actions": [[0.5] * 6] * 4}
        return status, body

    mark, cmd = _child(tmp_path)
    code = main(["guard", "--server", serve(behave), "--server-n", "3", "--deadline-ms", "20",
                 *cmd])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1 and not mark.exists(), out
    assert "server: FAILED" in out and "not started" in out
    word = {"slow": "deadline", "nan": "NaN", "frozen": "same actions"}[bad]
    assert word in out


def test_json_carries_the_latency_and_deadline(serve, capsys):
    code, got = _guard_json(capsys, "--server", serve(_good), "--server-n", "4",
                            "--deadline-ms", "500")  # fmt: skip
    assert code == 0 and got["verdict"] == "ok", got
    (check,) = got["checks"]
    assert check["check"] == "server" and check["ok"] is True
    assert set(check["latency_ms"]) == {"p50", "p95", "p99", "max"}
    assert check["deadline_ms"] == 500 and check["calls"] == 4
    assert check["action_shape"] == [4, 6] and check["problems"] == []


def test_an_unreachable_server_exits_2_and_starts_nothing(capsys, tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mark, cmd = _child(tmp_path)
    code = main(["guard", "--server", f"http://127.0.0.1:{port}/act", "--server-n", "2",
                 "--server-timeout", "2", *cmd])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 2 and not mark.exists()
    assert "could not reach" in err and "--server" in err


def test_websocket_without_the_extra_exits_2(monkeypatch, capsys):
    monkeypatch.setattr(server_check, "_ws_modules", lambda: None)
    code, got = _guard_json(capsys, "--server", "ws://127.0.0.1:1")
    assert code == 2 and "relia-robotics[server]" in got["error"]


def test_server_runs_alongside_the_other_checks(serve, capsys, tmp_path):
    ok, bad = _cals(tmp_path)
    code, got = _guard_json(capsys, "--calibration", bad, "--calibration-ref", ok,
                            "--server", serve(_good), "--server-n", "3")  # fmt: skip
    assert code == 1 and got["failed"] == ["calibration"], got
    assert [c["check"] for c in got["checks"]] == ["calibration", "server"]
    mark, cmd = _child(tmp_path)
    code = main(["guard", "--calibration", bad, "--calibration-ref", ok, "--server",
                 serve(_good), "--server-n", "3", "--force", *cmd])  # fmt: skip
    assert code == 0 and mark.exists()


def test_server_obs_is_sent(serve, capsys, tmp_path):
    seen = []

    def record(obs, i):
        seen.append(obs)
        return 200, {"actions": [[float(sum(obs["observation/state"]))] * 6] * 2}

    f = tmp_path / "obs.json"
    f.write_text(json.dumps({"observation/state": [0.1] * 8, "prompt": "pick"}))
    code, got = _guard_json(capsys, "--server", serve(record), "--server-n", "3",
                            "--server-obs", str(f))  # fmt: skip
    assert code == 0, got
    assert seen and all(o["prompt"] == "pick" for o in seen)
    assert got["checks"][0]["synthetic_probe"] is False


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["--fps", "30", "--chunk-size", "10", "--calibration", "x.json"], "--server"),
        (["--server", "ftp://x"], "URL"),
        (["--server", "http://x", "--chunk-size", "10"], "needs --fps"),
        (["--server", "http://x", "--server-n", "1"], "at least 2"),
        (["--server", "http://x", "--server-obs", "/nonexistent.json"], "--server-obs"),
        (["--server", "http://x", "--save-ref", "d", "--policy", "p"], "--save-ref"),
    ],
)
def test_bad_server_arguments_exit_2(capsys, argv, says):
    code, got = _guard_json(capsys, *argv)
    assert code == 2 and says in got["error"], got

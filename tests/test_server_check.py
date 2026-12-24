"""Tester: relia check-server probes a remote policy server (HTTP JSON, or OpenPI's websocket +
msgpack protocol) for latency against the action-chunk deadline and for broken outputs."""

import http.server
import json
import socket
import threading
import time

import numpy as np
import pytest

from relia.checks import server_check
from relia.cli import main


def _http_server(behave, port=0):
    """A local HTTP policy server; behave(obs, call_index) -> (status, body dict or str)."""
    calls = {"n": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            obs = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = behave(obs, calls["n"])
            calls["n"] += 1
            raw = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/act"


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


def _good(obs, _i):  # actions follow the observed state, like a real policy
    s = float(np.sum(obs["state"]))
    return 200, {"actions": [[s + j * 0.1 for j in range(6)] for _ in range(4)]}


def _run(capsys, *argv):
    code = main(["check-server", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_a_healthy_server_passes(serve, capsys):
    url = serve(_good)
    code, got = _run(capsys, url, "--n", "6", "--fps", "30", "--chunk-size", "50")
    assert code == 0 and got["verdict"] == "ok", got
    assert got["calls"] == 6 and got["warmup"] == 2
    assert got["deadline_ms"] == pytest.approx(50 / 30 * 1000)
    assert set(got["latency_ms"]) == {"p50", "p95", "p99", "max"}
    assert got["action_shape"] == [4, 6] and got["distinct_outputs"] == 6
    assert main(["check-server", url, "--n", "4"]) == 0
    out = capsys.readouterr().out
    assert "p95" in out and "no deadline given" in out


def test_a_server_slower_than_the_chunk_deadline_fails(serve, capsys):
    def slow(obs, i):
        time.sleep(0.06)
        return _good(obs, i)

    code, got = _run(capsys, serve(slow), "--n", "4", "--deadline-ms", "20")
    assert code == 1 and got["latency_ms"]["p95"] > 20
    assert any("deadline" in p for p in got["problems"])


def test_nan_in_the_actions_fails(serve, capsys):
    def nan(obs, i):
        status, body = _good(obs, i)
        body["actions"][2][3] = float("nan")
        return status, body

    code, got = _run(capsys, serve(nan), "--n", "3")
    assert code == 1 and any("NaN" in p for p in got["problems"])


def test_the_same_actions_for_every_input_fail_as_frozen(serve, capsys):
    code, got = _run(capsys, serve(lambda o, i: (200, {"actions": [[0.5] * 6] * 4})), "--n", "4")
    assert code == 1 and got["distinct_outputs"] == 1
    assert any("same actions" in p for p in got["problems"])
    code, got = _run(capsys, serve(lambda o, i: (200, {"actions": [[0.5] * 6] * 4})), "--n", "4",
                     "--no-sensitivity")  # fmt: skip
    assert code == 0, got


def test_a_changing_action_shape_fails(serve, capsys):
    def shifty(obs, i):
        return 200, {"actions": [[float(i)] * (6 if i % 2 else 7)] * 4}

    code, got = _run(capsys, serve(shifty), "--n", "4")
    assert code == 1 and any("shape" in p for p in got["problems"])


@pytest.mark.parametrize(
    ("behave", "says"),
    [
        (lambda o, i: (500, "Traceback: KeyError 'observation/image'"), "HTTP 500"),
        (lambda o, i: (200, {"result": 1}), "no actions"),
        (lambda o, i: (200, "not json"), "not JSON"),
        (lambda o, i: (200, {"actions": [["a", "b"]]}), "numbers"),
    ],
)
def test_server_errors_exit_2(serve, capsys, behave, says):
    code, got = _run(capsys, serve(behave), "--n", "3")
    assert code == 2 and says in got["error"], got


def test_an_unreachable_server_exits_2(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code, got = _run(capsys, f"http://127.0.0.1:{port}/act", "--n", "2", "--timeout", "2")
    assert code == 2 and "could not reach" in got["error"]


def test_a_timeout_exits_2(serve, capsys):
    def hang(obs, i):
        time.sleep(1.5)
        return _good(obs, i)

    code, got = _run(capsys, serve(hang), "--n", "2", "--timeout", "0.3")
    assert code == 2 and "timed out" in got["error"]


def test_obs_file_is_sent_and_varied(serve, capsys, tmp_path):
    seen = []

    def record(obs, i):
        seen.append(obs)
        return 200, {"actions": [[float(np.sum(obs["observation/state"]))] * 6] * 2}

    f = tmp_path / "obs.json"
    f.write_text(json.dumps({"observation/state": [0.1] * 8, "prompt": "pick up the block"}))
    code, got = _run(capsys, serve(record), "--n", "3", "--obs", str(f))
    assert code == 0, got
    assert all(
        o["prompt"] == "pick up the block" and len(o["observation/state"]) == 8 for o in seen
    )
    assert len({json.dumps(o["observation/state"]) for o in seen}) == len(seen)


@pytest.mark.parametrize(
    "argv",
    [
        ["ftp://x"],
        ["http://x", "--n", "1"],
        ["http://x", "--chunk-size", "10"],
        ["http://x", "--fps", "30", "--chunk-size", "10", "--deadline-ms", "5"],
        ["http://x", "--deadline-ms", "-1"],
        ["http://x", "--obs", "/nonexistent/obs.json"],
    ],
)
def test_bad_arguments_exit_2(capsys, argv):
    code, got = _run(capsys, *argv)
    assert code == 2 and got["error"]


def test_websocket_without_the_extra_says_how_to_install(monkeypatch, capsys):
    monkeypatch.setattr(server_check, "_ws_modules", lambda: None)
    code, got = _run(capsys, "ws://127.0.0.1:9/", "--n", "2")
    assert code == 2 and "relia-robotics[server]" in got["error"]


def test_msgpack_arrays_round_trip_in_openpi_layout():
    pytest.importorskip("msgpack")
    obs = {"state": np.arange(6, dtype=np.float32), "img": np.zeros((2, 2, 3), np.uint8),
           "prompt": "x"}  # fmt: skip
    back = server_check.unpackb(server_check.packb(obs))
    assert back["prompt"] == "x" and back["img"].dtype == np.uint8
    np.testing.assert_array_equal(back["state"], obs["state"])


def test_an_openpi_websocket_server(capsys):
    pytest.importorskip("msgpack")
    sync_server = pytest.importorskip("websockets.sync.server")

    def handler(ws):  # OpenPI's WebsocketPolicyServer: metadata first, then infer per message
        ws.send(server_check.packb({"policy": "stub"}))
        for msg in ws:
            obs = server_check.unpackb(msg)
            s = float(np.sum(obs["state"]))
            ws.send(server_check.packb({
                "actions": np.full((10, 7), s, dtype=np.float32),
                "server_timing": {"infer_ms": 1.0},
            }))  # fmt: skip

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.socket.getsockname()[1]
        code, got = _run(capsys, f"ws://127.0.0.1:{port}", "--n", "4", "--deadline-ms", "2000")
    finally:
        srv.shutdown()
    assert code == 0 and got["action_shape"] == [10, 7] and got["transport"] == "openpi-ws", got
    assert got["server_metadata"] == {"policy": "stub"}


def test_a_text_frame_from_openpi_is_a_server_error(capsys):
    pytest.importorskip("msgpack")
    sync_server = pytest.importorskip("websockets.sync.server")

    def handler(ws):
        ws.send(server_check.packb({}))
        for _ in ws:
            ws.send("Traceback (most recent call last): KeyError: 'observation/image'")

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.socket.getsockname()[1]
        code, got = _run(capsys, f"ws://127.0.0.1:{port}", "--n", "2")
    finally:
        srv.shutdown()
    assert code == 2 and "observation/image" in got["error"] and "--obs" in got["error"]

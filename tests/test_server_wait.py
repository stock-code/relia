"""Tester: relia check-server --wait (guard --server-wait) waits for a policy server that is still
loading its weights, keeps that wait out of the latency, and never waits on an answer that more
time can't change (a refused token, a rejected observation, a bad URL)."""

import json
import re
import socket
import threading
import time

import pytest
from test_guard import _child
from test_server_check import _good, _http_server

from relia.checks import server_check
from relia.cli import main

TOKEN = "s3cret-token-xyz"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def later():
    """start(delay, port, serve): run serve(port) -> stop() after delay seconds."""
    timers, stops = [], []

    def start(delay, port, serve):
        t = threading.Timer(delay, lambda: stops.append(serve(port)))
        t.start()
        timers.append(t)

    yield start
    for t in timers:
        t.join(5)
    for stop in stops:
        stop()


def _http(behave=_good):
    def serve(port):
        srv, _ = _http_server(behave, port)
        return srv.shutdown

    return serve


def _run(capsys, *argv):
    t0 = time.monotonic()
    code = main([*argv, "--json"])
    took = time.monotonic() - t0
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err
    return code, json.loads(out.out), took, out.err


@pytest.mark.parametrize("warmup", ["2", "0"])
def test_wait_covers_the_startup_and_stays_out_of_the_latency(later, capsys, warmup):
    port = _free_port()
    later(0.4, port, _http())
    code, got, took, err = _run(capsys, "check-server", f"http://127.0.0.1:{port}/act", "--n", "4",
                                "--warmup", warmup, "--wait", "10")  # fmt: skip
    assert code == 0 and got["calls"] == 4, got
    assert 0.3 < took < 5 and got["latency_ms"]["max"] < 300
    assert err.count("waiting up to 10 s") == 1


def test_without_wait_an_unreachable_server_still_fails_at_once(capsys):
    url = f"http://127.0.0.1:{_free_port()}/act"
    code, got, took, err = _run(capsys, "check-server", url)
    assert code == 2 and took < 1 and "waiting" not in got["error"] + err


@pytest.mark.parametrize("scheme", ["http", "ws", "zmq"])
def test_an_expired_wait_says_how_long_and_leaks_nothing(capsys, monkeypatch, scheme):
    if scheme != "http":
        pytest.importorskip({"ws": "websockets", "zmq": "zmq"}[scheme])
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    tail = "" if scheme == "zmq" else "/act?key=hunter2"
    url = f"{scheme}://127.0.0.1:{_free_port()}{tail}"
    code, got, took, err = _run(capsys, "check-server", url, "--wait", "0.3")
    assert code == 2 and 0.25 < took < 3
    assert "could not reach" in got["error"]
    said = re.search(r"after waiting (\d+\.\d) s for it to start", got["error"])
    assert said and 0.3 <= float(said[1]) < 3, got["error"]  # a loaded machine takes longer
    assert "hunter2" not in got["error"] + err and "--obs" not in got["error"]
    assert main(["check-server", url, "--wait", "0.1", "--markdown"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "hunter2" not in out.err and TOKEN not in out.err


@pytest.mark.parametrize(("status", "says"), [(401, "401"), (403, "403"), (400, "400")])
def test_an_answer_is_never_waited_on(later, capsys, status, says):
    srv, url = _http_server(lambda o, i: (status, "no"))
    try:
        code, got, took, _ = _run(capsys, "check-server", url, "--wait", "20")
    finally:
        srv.shutdown()
    assert code == 2 and took < 2 and says in got["error"] and "after waiting" not in got["error"]


@pytest.mark.parametrize("wait", ["-1", "nan", "inf"])
def test_a_bad_wait_exits_2(capsys, wait):
    code, got, _, _ = _run(capsys, "check-server", "http://127.0.0.1:9/act", f"--wait={wait}")
    assert code == 2 and "--wait" in got["error"]
    code, got, _, _ = _run(capsys, "guard", "--server", "http://127.0.0.1:9/act",
                           f"--server-wait={wait}")  # fmt: skip
    assert code == 2 and "--server-wait" in got["error"]


def test_a_port_that_accepts_and_hangs_up_is_still_starting(later, capsys):
    # a published container port: the proxy accepts before the server inside listens
    lst = socket.create_server(("127.0.0.1", 0))
    port = lst.getsockname()[1]

    def hang_up():
        for _ in range(2):
            lst.accept()[0].close()
        lst.close()
        stops.append(_http()(port))

    stops = []
    t = threading.Thread(target=hang_up, daemon=True)
    t.start()
    try:
        code, got, _, _ = _run(capsys, "check-server", f"http://127.0.0.1:{port}/act", "--n", "2",
                               "--wait", "10")  # fmt: skip
        assert code == 0, got
    finally:
        t.join(5)
        for stop in stops:
            stop()


def test_a_password_in_the_url_is_never_printed(capsys):
    for url in ("http://bob:hunter2@127.0.0.1/act", "http://bob:hunter2@127.0.0.1:9/act"):
        code, got, took, err = _run(capsys, "check-server", url, "--wait", "5")
        assert code == 2 and took < 3
        assert "hunter2" not in got["error"] + err


def test_a_websocket_server_that_starts_late(later, capsys):
    pytest.importorskip("msgpack")
    ws = pytest.importorskip("websockets.sync.server")
    port = _free_port()

    def handler(conn):
        conn.send(server_check.packb({"env": "test"}))
        for msg in conn:
            obs = server_check.unpackb(msg)
            conn.send(server_check.packb({"actions": [[float(x) for x in obs["state"]]]}))

    def serve(p):
        srv = ws.serve(handler, "127.0.0.1", p, compression=None)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv.shutdown

    later(0.4, port, serve)
    code, got, _, _ = _run(capsys, "check-server", f"ws://127.0.0.1:{port}", "--n", "3",
                           "--wait", "10")  # fmt: skip
    assert code == 0 and got["latency_ms"]["max"] < 300, got


def test_a_groot_server_that_starts_late(capsys, tmp_path):
    pytest.importorskip("zmq")
    from test_server_groot import _good as groot_good
    from test_server_groot import _groot_server, _obs

    port, got_srv = _free_port(), []
    t = threading.Timer(0.6, lambda: got_srv.append(_groot_server(groot_good, port=port)))
    t.start()
    try:  # --timeout 0.2: the wait, not the per-call timeout, decides how long to try
        code, got, _, _ = _run(capsys, "check-server", f"zmq://127.0.0.1:{port}", "--n", "3",
                               "--obs", str(_obs(tmp_path)), "--timeout", "0.2",
                               "--wait", "10")  # fmt: skip
        assert code == 0, got
    finally:
        t.join(5)
        for _, stop, th in got_srv:
            stop.set()
            th.join(2)


def test_guard_waits_for_the_server_then_starts_the_command(later, capsys, tmp_path):
    mark, cmd = _child(tmp_path)
    port = _free_port()
    later(0.4, port, _http())
    code = main(["guard", "--server", f"http://127.0.0.1:{port}/act", "--server-n", "3",
                 "--server-wait", "10", *cmd])  # fmt: skip
    assert code == 0 and mark.exists(), capsys.readouterr().out


def test_guard_server_wait_needs_a_server(capsys):
    assert main(["guard", "--server-wait", "5"]) == 2
    assert "--server-wait" in capsys.readouterr().err


def test_a_big_observation_refused_before_it_is_read_is_not_waited_on(capsys, tmp_path):
    # the server answers 401 and hangs up mid-upload: relia's send breaks, but the server is up
    lst = socket.create_server(("127.0.0.1", 0))

    def refuse():
        while True:
            try:
                conn, _ = lst.accept()
            except OSError:
                return
            conn.recv(2000)
            conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
            conn.close()

    threading.Thread(target=refuse, daemon=True).start()
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"image": [[[1, 2, 3]] * 400] * 400}))
    url = f"http://127.0.0.1:{lst.getsockname()[1]}/act"
    try:
        code, got, took, _ = _run(capsys, "check-server", url, "--obs", str(obs), "--wait", "20")
    finally:
        lst.close()
    assert code == 2 and took < 5 and "after waiting" not in got["error"]


def test_a_ping_that_ends_a_moment_early_is_not_followed_by_a_sliver_of_a_try(monkeypatch):
    # seen on Linux: ZeroMQ's timeout fired just before the wait ran out, so one more 0.1 s try
    # overran the wait and the error said "no reply within 0.1 s"
    tries, now = [], [100.0]  # our own clock: a real sleep oversleeps on macOS

    class Clock:
        monotonic = staticmethod(lambda: now[0])

        @staticmethod
        def sleep(s):
            now[0] += s

    def connect(url, timeout, ping_timeout):
        tries.append(ping_timeout)
        Clock.sleep(ping_timeout - 0.002)
        raise server_check.NotUp(f"no reply to ping within {ping_timeout:.3g} s")

    monkeypatch.setattr(server_check, "connect", connect)
    monkeypatch.setattr(server_check, "time", Clock)
    with pytest.raises(server_check.NotUp, match=r"within 0\.3 s, after waiting 0\.3 s"):
        server_check.connect_when_up("zmq://127.0.0.1:9", 10, 0.3)
    assert len(tries) == 1

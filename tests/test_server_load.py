"""check-server --concurrency N: several clients at once against local servers that are healthy,
one-at-a-time, racy or broken under load; --concurrency 1 stays what it was."""

import json
import threading
import time

import numpy as np
import pytest
from test_server_check import _good, _run, serve  # noqa: F401  (serve is a fixture)

from relia.checks import server_check, server_load
from relia.cli import main

N = ["--n", "6", "--warmup", "1"]


def _two(obs, _i):
    """Actions that tell observations well apart."""
    s = float(np.sum(obs["state"])) * 10
    return 200, {"actions": [[s + j for j in range(6)] for _ in range(4)]}


def _one_at_a_time(seconds):
    lock = threading.Lock()

    def behave(obs, i):
        with lock:
            time.sleep(seconds)
        return _two(obs, i)

    return behave


def test_a_healthy_server_passes_with_several_clients(serve, capsys):  # noqa: F811
    code, got = _run(capsys, serve(_two), *N, "--concurrency", "3", "--deadline-ms", "2000")
    c = got["concurrency"]
    assert code == 0 and got["problems"] == [], got
    assert (c["clients"], c["calls"], c["failed_calls"], c["deadline_misses"]) == (3, 18, 0, 0)
    assert c["replies_checked"] and c["mixed_up"] == c["changed"] == 0
    assert [p["answered"] for p in c["per_client"]] == [6, 6, 6]


def test_a_server_that_answers_one_at_a_time_misses_the_deadline(serve, capsys):  # noqa: F811
    url = serve(_one_at_a_time(0.15))
    code, got = _run(capsys, url, *N, "--deadline-ms", "240")
    assert code == 0, got  # alone it is in time
    code, got = _run(capsys, url, *N, "--deadline-ms", "240", "--concurrency", "2")
    assert code == 1 and got["latency_ms"]["p95"] < 240, got
    assert got["concurrency"]["latency_ms"]["p95"] > 240
    assert any("2 clients at once" in p and "deadline" in p for p in got["problems"])
    # sent far enough apart, the same two robots are served in time
    code, got = _run(capsys, url, *N, "--deadline-ms", "240", "--concurrency", "2",
                     "--stagger-ms", "260")  # fmt: skip
    assert code == 0 and got["concurrency"]["stagger_ms"] == 260, got


def test_a_server_that_swaps_overlapping_replies_fails(serve, capsys):  # noqa: F811
    last = {}

    def racy(obs, i):  # one shared slot for the request being served, no lock
        last["obs"] = obs
        time.sleep(0.03)
        return _two(last["obs"], i)

    code, got = _run(capsys, serve(racy), *N, "--concurrency", "2")
    assert code == 1 and got["concurrency"]["mixed_up"] > 0, got
    assert any("another observation" in p for p in got["problems"])
    code, got = _run(capsys, serve(racy), *N)
    assert code == 0  # one client at a time can't see it


def test_a_server_that_fails_under_load_says_how(serve, capsys):  # noqa: F811
    busy = threading.Semaphore(1)

    def refuses(obs, i):
        if not busy.acquire(blocking=False):
            return 503, "ConcurrencyError: already serving a request"
        try:
            time.sleep(0.03)
            return _two(obs, i)
        finally:
            busy.release()

    code, got = _run(capsys, serve(refuses), *N, "--concurrency", "3")
    c = got["concurrency"]
    assert code == 1 and 0 < c["failed_calls"] < c["calls"], got
    assert any("ConcurrencyError" in p for p in got["problems"])


def test_a_shape_or_nan_that_shows_only_under_load_fails(serve, capsys):  # noqa: F811
    inside = {"n": 0}

    def odd(kind):
        def behave(obs, i):
            inside["n"] += 1
            time.sleep(0.03)
            crowd = inside["n"] > 1
            status, body = _two(obs, i)
            time.sleep(0.01)
            inside["n"] -= 1
            if crowd and kind == "shape":
                body["actions"] = body["actions"] * 2
            if crowd and kind == "nan":
                body["actions"][0][0] = float("nan")
            return status, body

        return behave

    for kind, says in (("shape", "[8, 6] instead of [4, 6]"), ("nan", "NaN or Inf")):
        code, got = _run(capsys, serve(odd(kind)), *N, "--concurrency", "2")
        assert code == 1 and any(says in p for p in got["problems"]), (kind, got)


def test_a_sampling_policy_is_not_accused_but_an_exact_copy_is(serve, capsys):  # noqa: F811
    rng = np.random.default_rng(0)

    def samples(obs, i):
        _, body = _two(obs, i)
        return 200, {"actions": (np.array(body["actions"]) + rng.normal(0, 1)).tolist()}

    code, got = _run(capsys, serve(samples), *N, "--concurrency", "2")
    c = got["concurrency"]
    assert code == 0 and not c["replies_checked"] and "samples" in c["replies_reason"], got

    lock, held = threading.Lock(), {}

    def shared(obs, i):  # requests that overlap share whatever the first one computed
        with lock:
            first = not held
            if first:
                held["body"] = samples(obs, i)[1]
            mine = held["body"]
        time.sleep(0.03)
        if first:
            held.clear()
        return 200, mine

    code, got = _run(capsys, serve(shared), *N, "--concurrency", "2")
    assert code == 1 and got["concurrency"]["mixed_up"] > 0, got


def test_small_batching_differences_are_not_a_mix_up():
    alone = [np.full((2, 3), float(i)) for i in range(4)]
    calls = [(k, i, 5.0, alone[i] + 0.02, None) for k in range(2) for i in range(4)]
    got = server_load.judge(calls, alone, alone[:2], 2, 0.0, None, "http-json")
    assert got["problems"] == [] and got["replies_checked"]
    calls[3] = (0, 3, 5.0, alone[1], None)
    calls[4] = (1, 0, 5.0, alone[0] + 40.0, None)
    got = server_load.judge(calls, alone, alone[:2], 2, 0.0, None, "http-json")
    assert (got["mixed_up"], got["changed"]) == (1, 1) and len(got["problems"]) == 2


def test_one_client_is_exactly_what_it_was(serve, capsys):  # noqa: F811
    seen = []

    def count(obs, i):
        seen.append(i)
        return _good(obs, i)

    url = serve(count)
    _, plain = _run(capsys, url, *N)
    n = len(seen)
    _, one = _run(capsys, url, *N, "--concurrency", "1")
    assert len(seen) == 2 * n == 14 and "concurrency" not in one and set(one) == set(plain)


def test_plain_and_markdown_say_it(serve, capsys):  # noqa: F811
    url = serve(_two)
    argv = ["check-server", url, *N, "--concurrency", "2", "--stagger-ms", "5"]
    assert main([*argv, "--deadline-ms", "2000"]) == 0
    out = capsys.readouterr().out
    assert "2 clients at once, sending 5 ms apart" in out and "slowest client" in out
    assert main([*argv, "--markdown"]) == 0
    assert "| 2 clients at once | sending 5 ms apart: 12 calls" in capsys.readouterr().out
    assert main(["check-server", url, *N, "--markdown"]) == 0
    assert "Not checked" in capsys.readouterr().out


@pytest.mark.parametrize("argv,says", [
    (["--concurrency", "0"], "--concurrency"),
    (["--concurrency", "65"], "--concurrency"),
    (["--stagger-ms", "5"], "--concurrency"),
    (["--concurrency", "2", "--stagger-ms", "-1"], "--stagger-ms"),
])  # fmt: skip
def test_bad_values_exit_2(capsys, argv, says):
    code, got = _run(capsys, "http://127.0.0.1:9/act", *argv)
    assert code == 2 and says in got["error"]


def test_openpi_clients_have_a_websocket_each(capsys):
    pytest.importorskip("msgpack")
    sync_server = pytest.importorskip("websockets.sync.server")
    lock, opened = threading.Lock(), []

    def handler(ws):
        opened.append(ws)
        ws.send(server_check.packb({"policy": "stub"}))
        for msg in ws:
            s = float(np.sum(server_check.unpackb(msg)["state"])) * 10
            with lock:
                time.sleep(0.15)
            ws.send(server_check.packb({"actions": np.full((10, 7), s, dtype=np.float32)}))

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"ws://127.0.0.1:{srv.socket.getsockname()[1]}"
        code, got = _run(capsys, url, *N, "--deadline-ms", "240", "--concurrency", "2")
    finally:
        srv.shutdown()
    c = got["concurrency"]
    assert len(opened) == 3 and "one websocket per client" in c["connections"]
    assert code == 1 and c["replies_checked"] and c["mixed_up"] == 0 and c["deadline_misses"], got


def test_a_dropped_websocket_is_opened_again_and_counted(capsys):
    pytest.importorskip("msgpack")
    sync_server = pytest.importorskip("websockets.sync.server")
    busy = {"n": 0}

    def handler(ws):
        ws.send(server_check.packb({}))
        for msg in ws:
            busy["n"] += 1
            time.sleep(0.03)
            crowd = busy["n"] > 1
            time.sleep(0.01)
            busy["n"] -= 1
            if crowd:
                ws.send("ConcurrencyError: cannot call recv while another thread is running recv")
                return
            s = float(np.sum(server_check.unpackb(msg)["state"])) * 10
            ws.send(server_check.packb({"actions": np.full((10, 7), s, dtype=np.float32)}))

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"ws://127.0.0.1:{srv.socket.getsockname()[1]}"
        code, got = _run(capsys, url, *N, "--concurrency", "2")
    finally:
        srv.shutdown()
    assert code == 1 and any("ConcurrencyError" in p for p in got["problems"]), json.dumps(got)


def test_groot_clients_have_a_socket_each(capsys, tmp_path):
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    from test_server_groot import _groot_server, _obs

    def act(obs, _i):
        time.sleep(0.15)
        s = float(np.sum(obs["state"]["single_arm"])) * 10
        return [{"single_arm": np.full((1, 16, 6), s, dtype=np.float32)}, {}]

    url, stop, t = _groot_server(act)
    try:
        code, got = _run(capsys, url, *N, "--obs", _obs(tmp_path), "--deadline-ms", "240",
                         "--concurrency", "2")  # fmt: skip
    finally:
        stop.set()
        t.join(2)
    c = got["concurrency"]
    assert "one REQ socket per client" in c["connections"] and c["failed_calls"] == 0
    assert code == 1 and c["deadline_misses"] >= 5 and c["mixed_up"] == 0, got


def test_relias_own_encoding_is_not_the_servers_time(serve, capsys, tmp_path):  # noqa: F811
    # JSON for a camera image takes relia longer than this server takes to answer, and Python
    # encodes for one client at a time: counted, it made a parallel server look 3x slower
    def quick(obs, i):
        return 200, {"actions": [[float(i % 7) + 0.1 * j for j in range(6)]] * 4}

    f = tmp_path / "obs.json"
    f.write_text(json.dumps({"state": [0.1] * 6, "image": [[[7, 8, 9]] * 320] * 240}))
    from relia.checks.server_check import Http

    slow, real = [], Http.pack

    def pack(self, obs):
        slow.append(1)
        time.sleep(0.15)
        return real(self, obs)

    Http.pack = pack
    try:
        _, got = _run(capsys, serve(quick), *N, "--obs", str(f), "--no-sensitivity",
                         "--concurrency", "3")  # fmt: skip
    finally:
        Http.pack = real
    assert "not timed here" in got["concurrency"]["connections"]
    assert slow and got["latency_ms"]["p50"] > 150  # one client: still counted, as before
    assert got["concurrency"]["latency_ms"]["p50"] < 120, got["concurrency"]


def test_errors_under_load_never_show_the_token_or_the_urls_secrets(capsys, monkeypatch, serve):  # noqa: F811
    monkeypatch.setenv("RELIA_SERVER_TOKEN", "s3cret-token")
    busy = {"n": 0}

    def leaks(obs, i):
        busy["n"] += 1
        time.sleep(0.03)
        crowd = busy["n"] > 1
        time.sleep(0.01)
        busy["n"] -= 1
        return (500, "headers: Bearer s3cret-token") if crowd else _two(obs, i)

    url = serve(leaks) + "?key=hunter2"
    for extra in (["--json"], ["--markdown"], []):
        code = main(["check-server", url, *N, "--concurrency", "2", *extra])
        out = capsys.readouterr().out
        assert code == 1 and "HTTP 500" in out and "s3cret" not in out, out
    calls = [(0, 0, None, None, server_load.shown_error("http://h/a?key=hunter2", ValueError(
        "could not reach http://h/a?key=hunter2: s3cret-token")))]  # fmt: skip
    assert "hunter2" not in calls[0][4] and "s3cret" not in calls[0][4]


def test_a_reply_cut_off_under_load_is_a_failed_call(capsys):
    import socketserver

    busy, lock = {"n": 0}, threading.Lock()

    class Cut(socketserver.StreamRequestHandler):
        def handle(self):
            size = 0
            while (line := self.rfile.readline()) not in (b"\r\n", b""):
                if line.lower().startswith(b"content-length"):
                    size = int(line.split(b":")[1])
            obs = json.loads(self.rfile.read(size))
            with lock:
                busy["n"] += 1
            time.sleep(0.03)
            crowd = busy["n"] > 1
            time.sleep(0.01)
            with lock:
                busy["n"] -= 1
            body = json.dumps(_two(obs, 0)[1]).encode()
            head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            self.wfile.write(head.encode() + (body[:20] if crowd else body))

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Cut) as srv:
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/act"
        code, got = _run(capsys, url, *N, "--concurrency", "2")
        srv.shutdown()
    assert code == 1 and got["concurrency"]["failed_calls"] > 0, got
    assert any("before the whole reply" in p for p in got["problems"]), got["problems"]

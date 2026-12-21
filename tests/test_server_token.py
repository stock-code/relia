"""Tester: RELIA_SERVER_TOKEN reaches protected OpenPI websocket servers (Authorization: Api-Key,
as openpi-client sends it) and HTTP endpoints (Authorization: Bearer), and is never printed."""

import json
import threading

import numpy as np
import pytest
from test_server_check import _good, _http_server

from relia.checks import server_check
from relia.cli import main

TOKEN = "s3cret-token-xyz"


def _run(capsys, *argv):
    code = main(["check-server", *argv, "--json"])
    out = capsys.readouterr()
    assert TOKEN not in out.out and TOKEN not in out.err
    return code, json.loads(out.out)


def _guarded_http(seen, echo=False):
    """An HTTP policy endpoint that wants Authorization: Bearer TOKEN; echo=True puts the header
    it got into its 401 body, as some gateways do."""

    def behave(obs, i, headers=None):
        return _good(obs, i)

    srv, url = _http_server(behave)
    handler = srv.RequestHandlerClass
    plain = handler.do_POST

    def do_post(self):
        got = self.headers.get("Authorization")
        seen.append(got)
        if got != f"Bearer {TOKEN}":
            body = f"unauthorized: got {got}" if echo else "unauthorized"
            raw = body.encode()
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(401)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        plain(self)

    handler.do_POST = do_post
    return srv, url


@pytest.fixture
def http_guarded():
    started = []

    def start(seen, echo=False):
        srv, url = _guarded_http(seen, echo)
        started.append(srv)
        return url

    yield start
    for srv in started:
        srv.shutdown()


def test_http_sends_the_token_as_bearer(http_guarded, capsys, monkeypatch):
    seen = []
    url = http_guarded(seen)
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    code, got = _run(capsys, url, "--n", "3")
    assert code == 0 and got["verdict"] == "ok", got
    assert seen and set(seen) == {f"Bearer {TOKEN}"}


def test_http_401_without_a_token_names_the_variable(http_guarded, capsys, monkeypatch):
    monkeypatch.delenv("RELIA_SERVER_TOKEN", raising=False)
    seen = []
    code, got = _run(capsys, http_guarded(seen), "--n", "2")
    assert code == 2 and "HTTP 401" in got["error"] and "set RELIA_SERVER_TOKEN" in got["error"]
    assert seen == [None]


def test_http_wrong_token_is_said_and_never_echoed(http_guarded, capsys, monkeypatch):
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN + "-old")
    code, got = _run(capsys, http_guarded([], echo=True), "--n", "2")
    assert code == 2 and "does not match" in got["error"], got
    assert TOKEN not in got["error"]  # the server echoed it back; relia must not print it


def _ws_server(want_token: bool):
    sync_server = pytest.importorskip("websockets.sync.server")
    pytest.importorskip("msgpack")
    seen = []

    def check(connection, request):
        got = request.headers.get("Authorization")
        seen.append(got)
        if want_token and got != f"Api-Key {TOKEN}":
            return connection.respond(401, "Unauthorized\n")
        return None

    def handler(ws):  # OpenPI's WebsocketPolicyServer: metadata first, then infer per message
        ws.send(server_check.packb({"policy": "stub"}))
        for msg in ws:
            obs = server_check.unpackb(msg)
            s = float(np.sum(obs["state"]))
            ws.send(server_check.packb({"actions": np.full((10, 7), s, dtype=np.float32)}))

    srv = sync_server.serve(handler, "127.0.0.1", 0, process_request=check)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"ws://127.0.0.1:{srv.socket.getsockname()[1]}", seen


def test_websocket_sends_the_token_as_openpi_api_key(capsys, monkeypatch):
    srv, url, seen = _ws_server(want_token=True)
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    try:
        code, got = _run(capsys, url, "--n", "3")
    finally:
        srv.shutdown()
    assert code == 0 and got["transport"] == "openpi-ws", got
    assert seen == [f"Api-Key {TOKEN}"]


def test_websocket_rejected_handshake_names_the_variable(capsys, monkeypatch):
    srv, url, _ = _ws_server(want_token=True)
    monkeypatch.delenv("RELIA_SERVER_TOKEN", raising=False)
    try:
        code, got = _run(capsys, url, "--n", "2")
        assert code == 2 and "401" in got["error"] and "set RELIA_SERVER_TOKEN" in got["error"]
        assert "--obs" not in got["error"]
        monkeypatch.setenv("RELIA_SERVER_TOKEN", "wrong")
        code, got = _run(capsys, url, "--n", "2")
        assert code == 2 and "does not match" in got["error"], got
    finally:
        srv.shutdown()


def test_no_token_sends_no_header(capsys, monkeypatch):
    srv, url, seen = _ws_server(want_token=False)
    monkeypatch.delenv("RELIA_SERVER_TOKEN", raising=False)
    try:
        code, _ = _run(capsys, url, "--n", "2")
    finally:
        srv.shutdown()
    assert code == 0 and seen == [None]


def test_a_redirect_to_another_host_drops_the_token(capsys, monkeypatch):
    import http.server

    seen = []
    target, target_url = _http_server(lambda o, i: _good(o, i))
    plain = target.RequestHandlerClass.do_POST

    def record(self):
        seen.append(self.headers.get("Authorization"))
        plain(self)

    target.RequestHandlerClass.do_POST = record

    def record_get(self):  # urllib turns a POST into a GET on 302 and keeps the headers
        seen.append(self.headers.get("Authorization"))
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    target.RequestHandlerClass.do_GET = record_get
    other = target_url.replace("127.0.0.1", "localhost")  # another host name, same machine

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", other)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    gw = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    try:
        _run(capsys, f"http://127.0.0.1:{gw.server_address[1]}/act", "--n", "2")
    finally:
        gw.shutdown()
        target.shutdown()
    assert seen and all(h is None for h in seen), seen


@pytest.mark.parametrize("url", ["http://127.0.0.1:9/act", "ws://127.0.0.1:9"])
def test_a_token_with_a_newline_is_refused_unprinted(capsys, monkeypatch, url):
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN + "\n\x01")
    code, got = _run(capsys, url, "--n", "2")
    assert code == 2 and "RELIA_SERVER_TOKEN" in got["error"] and "crashed" not in got["error"]


def test_a_token_cut_by_the_body_limit_is_not_printed(http_guarded, capsys, monkeypatch):
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    srv, url = _http_server(lambda o, i: (401, "x" * 290 + f" got Bearer {TOKEN}"))
    try:
        code, got = _run(capsys, url, "--n", "2")
    finally:
        srv.shutdown()
    assert code == 2 and TOKEN[:6] not in got["error"], got


def test_an_echoed_token_in_a_ws_text_frame_is_redacted(capsys, monkeypatch):
    sync_server = pytest.importorskip("websockets.sync.server")
    pytest.importorskip("msgpack")

    def handler(ws):
        auth = ws.request.headers.get("Authorization")
        ws.send(server_check.packb({"policy": "stub"}))
        for _ in ws:
            ws.send(f"Traceback: bad request with Authorization: {auth}")

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    try:
        code, got = _run(capsys, f"ws://127.0.0.1:{srv.socket.getsockname()[1]}", "--n", "2")
    finally:
        srv.shutdown()
    assert code == 2 and "***" in got["error"]


def test_a_redirect_from_https_to_http_drops_the_token():
    import urllib.request

    req = urllib.request.Request(
        "https://gw.example/act", data=b"{}", headers={"Authorization": "Bearer x"}
    )
    handler = server_check._SameHostRedirects()
    new = handler.redirect_request(req, None, 302, "Found", {}, "http://gw.example/act")
    assert new is not None and not new.has_header("Authorization")
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://gw.example/other")
    assert same.has_header("Authorization")


def test_server_metadata_that_echoes_the_token_is_redacted(capsys, monkeypatch):
    sync_server = pytest.importorskip("websockets.sync.server")
    pytest.importorskip("msgpack")

    def handler(ws):
        auth = ws.request.headers.get("Authorization")
        ws.send(server_check.packb({"policy": "stub", "seen_headers": {"authorization": auth}}))
        for msg in ws:
            obs = server_check.unpackb(msg)
            s = float(np.sum(obs["state"]))
            ws.send(server_check.packb({"actions": np.full((4, 2), s, dtype=np.float32)}))

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("RELIA_SERVER_TOKEN", TOKEN)
    try:
        code, got = _run(capsys, f"ws://127.0.0.1:{srv.socket.getsockname()[1]}", "--n", "2")
    finally:
        srv.shutdown()
    assert code == 0 and got["server_metadata"]["seen_headers"]["authorization"] == "Api-Key ***"

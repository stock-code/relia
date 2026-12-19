"""Input that comes from outside: Hub IDs, the local review server, downloaded meshes, CI tokens."""

import http.client
import json
import threading
from pathlib import Path

import pytest
from test_review import failures

from relia.checks import preflight
from relia.core.review import MAX_BODY, make_server
from relia.sim import so101_sim

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "bad", ["../evil/repo", "foo@evil.com/bar", "a/b?x=1", "https://evil.com/x", "a/b#c", "a/../b"]
)
def test_load_config_rejects_what_is_not_a_hub_id_before_any_network_call(bad, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("urlopen called")

    monkeypatch.setattr(preflight.urllib.request, "urlopen", no_network)
    with pytest.raises(ValueError, match="Hugging Face"):
        preflight.load_config(bad)


def test_load_config_still_fetches_a_plain_hub_id(monkeypatch):
    seen = []

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"type": "act"}'

    def fake(url, timeout):
        seen.append(url)
        return R()

    monkeypatch.setattr(preflight.urllib.request, "urlopen", fake)
    assert preflight.load_config("lerobot/act_aloha_sim_transfer_cube_human") == {"type": "act"}
    assert preflight.load_config("lerobot/act_aloha_sim_transfer_cube_human/") == {"type": "act"}
    url = (
        "https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/resolve/main/config.json"
    )
    assert seen == [url, url]  # a trailing slash (tab completion) is the same repo


def _post(port, body: bytes, headers: dict):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", "/verdict")
    for k, v in headers.items():
        c.putheader(k, v)
    c.endheaders()
    if body:
        c.send(body)
    r = c.getresponse()
    out = r.status, r.read()
    c.close()
    return out


def test_review_server_caps_and_checks_verdict_posts(tmp_path):
    f, _ = failures(tmp_path)
    srv = make_server(f.parent, port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ok = json.dumps({"seed": 1012, "axis": "noise", "severity": 1.0, "verdict": "confirm"}).encode()
    try:
        assert _post(port, b"x", {"Content-Length": str(MAX_BODY + 1)})[0] == 413
        assert _post(port, b"", {"Content-Length": "abc"})[0] == 400
        assert _post(port, b"", {"Content-Length": "-5"})[0] == 400
        assert _post(port, b"", {})[0] == 400  # no Content-Length
        foreign = {"Content-Length": str(len(ok)), "Origin": "https://evil.example"}
        assert _post(port, ok, foreign)[0] == 403
        other_port = {"Content-Length": str(len(ok)), "Origin": f"http://127.0.0.1:{port + 1}"}
        assert _post(port, ok, other_port)[0] == 403
        same = {"Content-Length": str(len(ok)), "Origin": f"http://localhost:{port}"}
        assert _post(port, ok, same)[0] == 200
        assert _post(port, ok, {"Content-Length": str(len(ok))})[0] == 200  # curl: no Origin
    finally:
        srv.shutdown()
    assert (f.parent / "reviews.jsonl").read_text().count("\n") == 2


def test_fetch_model_pins_a_digest_for_every_file():
    files = {"so101.xml", "LICENSE"} | {f"assets/{m}" for m in so101_sim.MESHES}
    assert set(so101_sim.SHA256) == files
    assert all(len(d) == 64 for d in so101_sim.SHA256.values())


def test_fetch_model_rejects_a_tampered_download_and_keeps_nothing(tmp_path, monkeypatch):
    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"<mujoco>not the pinned file</mujoco>"

    monkeypatch.setattr(so101_sim.urllib.request, "urlopen", lambda url, timeout: R())
    with pytest.raises(ValueError, match="SHA-256"):
        so101_sim.fetch_model(tmp_path)
    left = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert left == []


def test_workflows_default_to_a_read_only_token():
    for wf in ("ci.yml", "sim.yml", "pr-title.yml"):
        text = (ROOT / ".github" / "workflows" / wf).read_text()
        assert "\npermissions:\n  contents: read\n" in text, wf
    dep = (ROOT / ".github" / "dependabot.yml").read_text()
    assert "package-ecosystem: github-actions" in dep

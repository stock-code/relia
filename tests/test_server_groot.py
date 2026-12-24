"""Tester: relia check-server zmq://host:port probes an Isaac-GR00T policy server (ZeroMQ REQ/REP,
msgpack with msgpack_numpy arrays) without ever unpickling what the server sends."""

import io
import json
import pickle
import socket
import threading
import time

import msgpack
import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from relia.checks import server_check  # noqa: E402
from relia.cli import main  # noqa: E402


def _nd(a):  # msgpack_numpy's encode, written out here so the test does not lean on relia's
    a = np.ascontiguousarray(a)
    return {b"nd": True, b"type": a.dtype.str, b"kind": b"", b"shape": list(a.shape),
            b"data": a.tobytes()}  # fmt: skip


def _encode(obj):
    if isinstance(obj, np.ndarray):
        return _nd(obj)
    return obj


def _decode(obj):
    if b"nd" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"type"]), shape=obj[b"shape"])
    return obj


def _groot_server(get_action, raw=None, token=None, port=None):
    """A local GR00T-style PolicyServer: ping, get_modality_config, get_action. get_action(obs,
    i) -> the reply object; raw(i) -> bytes sent as-is instead (for hostile payloads)."""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    if port is None:
        port = sock.bind_to_random_port("tcp://127.0.0.1")
    else:
        sock.bind(f"tcp://127.0.0.1:{port}")
    stop = threading.Event()
    calls = {"n": 0}

    def loop():
        sock.setsockopt(zmq.RCVTIMEO, 100)
        while not stop.is_set():
            try:
                msg = sock.recv()
            except zmq.Again:
                continue
            req = msgpack.unpackb(msg, object_hook=_decode, raw=False)
            ep = req.get("endpoint", "get_action")
            if token is not None and req.get("api_token") != token:  # as GR00T's _validate_token
                out = {"error": "Unauthorized: Invalid API token"}
            elif ep == "ping":
                out = {"status": "ok", "message": "Server is running"}
            elif ep == "get_modality_config":
                cfg = {"delta_indices": list(range(16)), "modality_keys": ["single_arm", "gripper"]}
                out = {"action": {"__ModalityConfig__": True, "as_json": cfg}}
            else:
                i = calls["n"]
                calls["n"] += 1
                if raw is not None:
                    sock.send(raw(i))
                    continue
                try:
                    out = get_action(req["data"]["observation"], i)
                except Exception as exc:  # as GR00T's server: the error goes back as a map
                    out = {"error": str(exc)}
            sock.send(msgpack.packb(out, default=_encode))
        sock.close(linger=0)
        ctx.term()

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return f"zmq://127.0.0.1:{port}", stop, t


@pytest.fixture
def groot():
    started = []

    def start(get_action, raw=None, token=None):
        url, stop, t = _groot_server(get_action, raw, token)
        started.append((stop, t))
        return url

    yield start
    for stop, t in started:
        stop.set()
        t.join(2)


def _good(obs, _i):  # GR00T's reply: (action dict of (B, T, D) arrays, info)
    s = float(np.sum(obs["state"]["single_arm"]))
    arm = np.full((1, 16, 6), s, dtype=np.float32) + np.arange(6, dtype=np.float32)
    return [{"single_arm": arm, "gripper": np.full((1, 16, 1), s / 2, dtype=np.float32)}, {}]


def _obs(tmp_path):
    f = tmp_path / "obs.json"
    f.write_text(json.dumps({
        "video": {"front": np.full((1, 1, 4, 4, 3), 120).tolist()},
        "state": {"single_arm": [[[0.1] * 6]], "gripper": [[[0.0]]]},
        "language": {"task": [["pick up the cube"]]},
    }))  # fmt: skip
    return str(f)


def _run(capsys, *argv):
    code = main(["check-server", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_a_healthy_groot_server_passes(groot, capsys, tmp_path):
    seen = []

    def record(obs, i):
        seen.append(obs)
        return _good(obs, i)

    url = groot(record)
    code, got = _run(capsys, url, "--obs", _obs(tmp_path), "--n", "5", "--fps", "30",
                     "--chunk-size", "16")  # fmt: skip
    assert code == 0 and got["verdict"] == "ok", got
    assert got["transport"] == "groot-zmq"
    assert got["action_shape"] == [1, 16, 7] and got["distinct_outputs"] == 5
    meta = got["server_metadata"]
    assert meta["ping"]["status"] == "ok"
    assert meta["action_keys"] == ["single_arm", "gripper"]
    assert meta["modality_config"]["action"]["as_json"]["modality_keys"] == [
        "single_arm",
        "gripper",
    ]
    obs = seen[0]
    assert obs["video"]["front"].dtype == np.uint8 and obs["video"]["front"].shape == (
        1,
        1,
        4,
        4,
        3,
    )
    assert obs["state"]["single_arm"].dtype == np.float32
    assert obs["language"]["task"] == [["pick up the cube"]]
    assert main(["check-server", url, "--obs", _obs(tmp_path), "--n", "3"]) == 0
    assert "groot-zmq" in capsys.readouterr().out


def test_a_slow_groot_server_misses_the_deadline(groot, capsys, tmp_path):
    def slow(obs, i):
        time.sleep(0.05)
        return _good(obs, i)

    code, got = _run(capsys, groot(slow), "--obs", _obs(tmp_path), "--n", "3",
                     "--deadline-ms", "10")  # fmt: skip
    assert code == 1 and any("deadline" in p for p in got["problems"])


def test_nan_and_frozen_groot_actions_fail(groot, capsys, tmp_path):
    def nan(obs, i):
        act, info = _good(obs, i)
        act["gripper"][0, 3, 0] = np.nan
        return [act, info]

    code, got = _run(capsys, groot(nan), "--obs", _obs(tmp_path), "--n", "3")
    assert code == 1 and any("NaN" in p for p in got["problems"])

    def frozen(obs, i):
        return _good({"state": {"single_arm": np.zeros(6)}}, i)

    code, got = _run(capsys, groot(frozen), "--obs", _obs(tmp_path), "--n", "3")
    assert code == 1 and got["distinct_outputs"] == 1


def test_an_error_reply_exits_2_and_asks_for_a_real_observation(groot, capsys):
    def picky(obs, i):
        raise KeyError("video")

    code, got = _run(capsys, groot(picky), "--n", "2")
    assert code == 2 and "server error" in got["error"] and "--obs" in got["error"], got


def test_a_token_server_needs_relia_server_token(groot, capsys, tmp_path, monkeypatch):
    url = groot(_good, token="s3cret")
    monkeypatch.delenv("RELIA_SERVER_TOKEN", raising=False)
    code, got = _run(capsys, url, "--obs", _obs(tmp_path), "--n", "2")
    assert code == 2 and "RELIA_SERVER_TOKEN" in got["error"], got
    assert "s3cret" not in json.dumps(got)

    monkeypatch.setenv("RELIA_SERVER_TOKEN", "wrong")
    code, got = _run(capsys, url, "--obs", _obs(tmp_path), "--n", "2")
    assert code == 2 and "Unauthorized" in got["error"] and "wrong" not in json.dumps(got), got

    monkeypatch.setenv("RELIA_SERVER_TOKEN", "s3cret")
    code, got = _run(capsys, url, "--obs", _obs(tmp_path), "--n", "3")
    assert code == 0 and got["verdict"] == "ok", got
    assert "s3cret" not in json.dumps(got)


def test_a_token_is_sent_only_when_set(groot, capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("RELIA_SERVER_TOKEN", "s3cret")
    code, got = _run(capsys, groot(_good), "--obs", _obs(tmp_path), "--n", "2")
    assert code == 0, got  # a server without a token ignores the field, as GR00T's does


def test_an_unreachable_groot_server_exits_2(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start = time.perf_counter()
    code, got = _run(capsys, f"zmq://127.0.0.1:{port}", "--n", "2", "--timeout", "0.5")
    assert code == 2 and "could not reach" in got["error"] and "--obs" not in got["error"]
    assert time.perf_counter() - start < 5


def test_a_hung_get_action_times_out(groot, capsys, tmp_path):
    def hang(obs, i):
        time.sleep(1.0)
        return _good(obs, i)

    code, got = _run(capsys, groot(hang), "--obs", _obs(tmp_path), "--n", "2", "--timeout", "0.3")
    assert code == 2 and "timed out" in got["error"]


def test_without_pyzmq_says_how_to_install(monkeypatch, capsys):
    monkeypatch.setattr(server_check, "_zmq_modules", lambda: None)
    code, got = _run(capsys, "zmq://127.0.0.1:5555")
    assert code == 2 and "relia-robotics[server]" in got["error"]
    assert "--obs" not in got["error"]


class _Boom:
    def __reduce__(self):  # unpickling this would run code: relia must refuse it unread
        return (eval, ("__import__('os').environ.setdefault('RELIA_PICKLED', '1')",))


@pytest.mark.parametrize("kind", ["object", "npy_object"])
def test_pickled_arrays_are_refused_not_loaded(groot, capsys, tmp_path, monkeypatch, kind):
    monkeypatch.delenv("RELIA_PICKLED", raising=False)
    if kind == "object":
        bad = {b"nd": True, b"type": "|O", b"kind": b"O", b"shape": [1],
               b"data": pickle.dumps(np.array([_Boom()], dtype=object))}  # fmt: skip
    else:
        buf = io.BytesIO()
        np.save(buf, np.array([_Boom()], dtype=object), allow_pickle=True)
        bad = {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    payload = msgpack.packb([{"single_arm": bad}, {}])
    code, got = _run(capsys, groot(None, raw=lambda i: payload), "--obs", _obs(tmp_path),
                     "--n", "2")  # fmt: skip
    assert code == 2 and "refus" in got["error"], got
    import os

    assert "RELIA_PICKLED" not in os.environ


def test_npy_arrays_from_older_servers_decode(groot, capsys, tmp_path):
    def npy(obs, i):
        act, info = _good(obs, i)
        out = {}
        for k, a in act.items():
            buf = io.BytesIO()
            np.save(buf, a, allow_pickle=False)
            out[k] = {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        return [out, info]

    code, got = _run(capsys, groot(npy), "--obs", _obs(tmp_path), "--n", "3")
    assert code == 0 and got["action_shape"] == [1, 16, 7], got


@pytest.mark.parametrize("url", ["zmq://127.0.0.1", "zmq://:5555", "zmq://host:port"])
def test_a_zmq_url_needs_host_and_port(capsys, url):
    code, got = _run(capsys, url)
    assert code == 2 and "zmq://host:port" in got["error"], got


def test_msgpack_numpy_arrays_round_trip():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    back = server_check.groot_unpackb(msgpack.packb({"x": a, "n": np.int64(3)}, default=_scalar))
    assert np.array_equal(back["x"], a) and back["x"].dtype == np.float32
    assert back["n"] == 3
    packed = server_check.groot_packb({"x": a})
    got = msgpack.unpackb(packed, object_hook=_decode, raw=False)
    assert np.array_equal(got["x"], a)


def _scalar(obj):  # msgpack_numpy's scalar layout: nd False
    if isinstance(obj, np.generic):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    return _encode(obj)


def test_chunk_jumps_over_zmq_name_the_joined_part(groot, capsys, tmp_path):
    def step(obs, i):  # smooth motion; the gripper part is shifted in every other chunk
        t = float(np.asarray(obs["state"]["t"]).ravel()[0])
        path = 1.0 + (t + np.arange(8))[None, :, None] * 0.01
        grip = path + 0.5 * (round(t) // 8 % 2)
        return {"action.arm": np.repeat(path, 2, axis=-1), "action.gripper": grip}, {}

    f = tmp_path / "episode.json"
    f.write_text(json.dumps([{"state": {"t": [float(i * 8)]}} for i in range(4)]))
    code, got = _run(capsys, groot(step), "--obs", str(f), "--max-boundary-jump", "5")
    assert code == 1 and got["chunk_jumps"]["worst"]["index"] == 2, got
    assert got["chunk_jumps"]["worst"]["ratio"] > 40

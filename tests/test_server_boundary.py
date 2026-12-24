"""check-server measures the jump from one action chunk to the next, and only when it can: the
replies must follow each other in time, so --obs has to be a list of consecutive observations.
Replies to one observation, nudged, all start at the same moment: a policy that moves "jumps" back
to the start of its chunk each time, although nothing is wrong with it."""

import json

import numpy as np
import pytest
from test_server_check import _http_server, _run

from relia.checks.server_check import chunk_jumps
from relia.cli import main

H, D = 10, 3


def _path(start, h=H):  # a smooth motion: every joint moves by its own steady step
    t = np.arange(start, start + h)[:, None]
    return 1.0 + t * np.array([0.01, 0.02, 0.03])


def _chunks(k=4, offset=0.0, joint=1):
    out = []
    for i in range(k):
        c = _path(i * H)
        c[:, joint] += offset * (i % 2)  # every other chunk is shifted: a jump at each boundary
        out.append(c)
    return out


@pytest.fixture
def follow():
    """A server that plays a recorded path from the observed time: serve(jump) -> url."""
    started = []

    def start(jump=0.0, h=H):
        def behave(obs, _i):
            t = round(float(obs["t"][0]))
            c = _path(t, h)
            c[:, 1] += jump * (t // h % 2)
            return 200, {"actions": c.tolist()}

        srv, url = _http_server(behave)
        started.append(srv)
        return url

    yield start
    for srv in started:
        srv.shutdown()


def _episode(tmp_path, k=4, step=H):
    f = tmp_path / "episode.json"
    f.write_text(json.dumps([{"t": [float(i * step)]} for i in range(k)]))
    return str(f)


# ---- the measurement ------------------------------------------------------------------------


def test_a_smooth_motion_has_no_jump():
    got = chunk_jumps(_chunks())
    assert got["checked"] and got["boundaries"] == 3 and got["played"] == H
    assert got["worst"]["ratio"] == pytest.approx(1.0)


def test_a_jump_is_measured_on_the_joint_that_jumps():
    got = chunk_jumps(_chunks(offset=0.5))
    w = got["worst"]
    assert w["index"] == 1 and w["name"] == "dimension 1"
    assert w["jump_max"] == pytest.approx(0.52) and w["step_p95"] == pytest.approx(0.02)
    assert w["usual_step"] == pytest.approx(0.02) and w["step_median"] == pytest.approx(0.02)
    assert w["ratio"] == pytest.approx(26.0) and w["boundary"] == 1
    assert len(got["per_dimension"]) == D
    assert chunk_jumps(_chunks(offset=0.5), names=["a", "b", "c"])["worst"]["name"] == "b"
    batched = chunk_jumps([c[None] for c in _chunks(offset=0.5)])  # (1, H, D)
    assert batched["worst"] == w


def test_only_the_actions_the_robot_plays_count():
    # Chunks of 10, 5 played: the next chunk starts where action 5 ended, not action 10.
    outs = [_path(i * 5) for i in range(4)]
    assert chunk_jumps(outs, played=5)["worst"]["ratio"] == pytest.approx(1.0)
    assert chunk_jumps(outs, played=5)["played"] == 5
    assert chunk_jumps(outs)["worst"]["ratio"] > 3
    assert chunk_jumps(outs, played=50)["played"] == H  # can't play more than the reply holds


def test_an_arm_that_holds_still_does_not_jump():
    rng = np.random.default_rng(0)
    still = [np.full((H, D), 1.5) for _ in range(4)]
    assert chunk_jumps(still)["worst"]["ratio"] == 0
    noisy = [c + rng.normal(0, 1e-4, c.shape) + 1e-3 * i for i, c in enumerate(still)]
    assert chunk_jumps(noisy)["worst"]["ratio"] < 1
    zeros = [np.zeros((H, D)) for _ in range(4)]
    assert chunk_jumps(zeros)["worst"]["ratio"] == 0
    # one still joint among moving ones: its small wobble is not a jump
    c = _chunks()
    for i, x in enumerate(c):
        x[:, 0] = 1e-3 * (i % 2)
    assert chunk_jumps(c)["worst"]["ratio"] < 2


@pytest.mark.parametrize(
    ("outs", "why"),
    [
        ([np.ones((1, D))] * 3, "one action"),
        ([np.ones(D)] * 3, "one action"),
        ([np.ones((2, H, D))] * 3, "shape"),
        ([np.ones((H, D)), np.ones((H, D + 1))], "shape"),
        ([np.ones((H, D)), np.full((H, D), np.nan)], "NaN"),
        ([np.ones((H, D))], "two"),
    ],
)
def test_what_cannot_be_measured_is_skipped_with_the_reason(outs, why):
    got = chunk_jumps(outs)
    assert got["checked"] is False and why in got["reason"], got


def test_a_robot_that_plays_one_action_per_call_is_skipped():
    got = chunk_jumps(_chunks(), played=1)
    assert got["checked"] is False and "one action" in got["reason"]


# ---- the command ----------------------------------------------------------------------------


def test_a_list_of_observations_is_sent_in_order_and_unchanged(follow, tmp_path, capsys):
    code, got = _run(capsys, follow(), "--obs", _episode(tmp_path, k=5))
    assert code == 0 and got["calls"] == 5, got
    assert got["chunk_jumps"]["boundaries"] == 4
    assert got["chunk_jumps"]["worst"]["ratio"] == pytest.approx(1.0)  # a nudge would show here


def test_a_jump_is_reported_and_fails_only_past_the_limit_you_set(follow, tmp_path, capsys):
    url, ep = follow(jump=0.5), _episode(tmp_path)
    code, got = _run(capsys, url, "--obs", ep)
    assert code == 0 and got["chunk_jumps"]["worst"]["ratio"] == pytest.approx(26.0)
    assert got["chunk_jumps"]["limit"] is None
    assert _run(capsys, url, "--obs", ep, "--max-boundary-jump", "30")[0] == 0
    code, got = _run(capsys, url, "--obs", ep, "--max-boundary-jump", "10")
    assert code == 1 and got["verdict"] == "failed"
    assert any("dimension 1" in p and "26" in p for p in got["problems"]), got["problems"]


def test_plain_and_markdown_say_the_same(follow, tmp_path, capsys):
    url, ep = follow(jump=0.5), _episode(tmp_path)
    assert main(["check-server", url, "--obs", ep]) == 0
    out = capsys.readouterr().out
    assert "chunk boundaries: " in out and "26.0x" in out and "dimension 1" in out
    assert main(["check-server", url, "--obs", ep, "--markdown", "--max-boundary-jump", "10"]) == 1
    card = capsys.readouterr().out
    assert "| Chunk boundaries |" in card and "26.0x" in card and "FAIL" in card


def test_one_observation_is_not_judged(follow, tmp_path, capsys):
    f = tmp_path / "one.json"
    f.write_text(json.dumps({"t": [100.0]}))
    code, got = _run(capsys, follow(), "--obs", str(f))
    assert code == 0 and got["chunk_jumps"]["checked"] is False
    assert "list of consecutive observations" in got["chunk_jumps"]["reason"]
    assert main(["check-server", follow(), "--obs", str(f), "--markdown"]) == 0
    assert "chunk boundaries (" in capsys.readouterr().out.split("Not checked:")[1]


def test_a_limit_that_cannot_be_checked_is_bad_input_not_a_pass(follow, tmp_path, capsys):
    f = tmp_path / "one.json"
    f.write_text(json.dumps({"t": [100.0]}))
    ep = _episode(tmp_path)
    for argv, why in (
        ([follow(), "--obs", str(f), "--max-boundary-jump", "10"], "list"),
        ([follow(), "--max-boundary-jump", "10"], "list"),
        ([follow(h=1), "--obs", ep, "--max-boundary-jump", "10"], "one action"),
        ([follow(), "--obs", ep, "--max-boundary-jump", "0"], "above 0"),
        ([follow(), "--obs", ep, "--n", "4"], "--n"),
    ):
        code, got = _run(capsys, *argv)
        assert code == 2 and why in got["error"], (argv, got)


@pytest.mark.parametrize("body", ["[]", '[{"t": [0]}]', '[{"t": [0]}, 3]'])
def test_a_bad_observation_list_is_bad_input(follow, tmp_path, capsys, body):
    f = tmp_path / "bad.json"
    f.write_text(body)
    code, got = _run(capsys, follow(), "--obs", str(f))
    assert code == 2 and "--obs" in got["error"], got


def test_a_frozen_server_is_still_caught_with_a_list(tmp_path, capsys):
    srv, url = _http_server(lambda *_: (200, {"actions": _path(0).tolist()}))
    code, got = _run(capsys, url, "--obs", _episode(tmp_path))
    assert code == 1 and "same actions" in got["problems"][0]
    f = tmp_path / "same.json"  # the same observation repeated: the same actions are right
    f.write_text(json.dumps([{"t": [0.0]}] * 3))
    code, got = _run(capsys, url, "--obs", str(f))
    srv.shutdown()
    assert code == 0 and got["sensitivity_checked"] is False


def test_guard_takes_a_list_too(follow, tmp_path, capsys):
    ep = _episode(tmp_path)
    assert main(["guard", "--server", follow(), "--server-obs", ep, "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["checks"][0]
    assert entry["calls"] == 4 and entry["chunk_jumps"]["checked"]


def test_openpi_websocket_replies_are_measured_too(tmp_path, capsys):
    import threading

    from relia.checks import server_check

    pytest.importorskip("msgpack")
    sync_server = pytest.importorskip("websockets.sync.server")

    def handler(ws):
        ws.send(server_check.packb({}))
        for msg in ws:
            t = round(float(server_check.unpackb(msg)["t"][0]))
            c = _path(t)
            c[:, 1] += 0.5 * (t // H % 2)
            ws.send(server_check.packb({"actions": c}))

    srv = sync_server.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"ws://127.0.0.1:{srv.socket.getsockname()[1]}"
        code, got = _run(capsys, url, "--obs", _episode(tmp_path), "--max-boundary-jump", "10")
    finally:
        srv.shutdown()
    assert code == 1 and got["chunk_jumps"]["worst"]["ratio"] == pytest.approx(26.0)


def test_the_documented_command_runs_with_a_partly_played_chunk(follow, tmp_path, capsys):
    argv = (follow(), "--obs", _episode(tmp_path, step=5), "--fps", "15", "--chunk-size", "5")
    code, got = _run(capsys, *argv)
    assert code == 0 and got["chunk_jumps"]["played"] == 5
    assert got["chunk_jumps"]["worst"]["ratio"] == pytest.approx(1.0)


def test_an_on_off_gripper_that_toggles_between_chunks_is_not_a_jump():
    # NVIDIA/Isaac-GR00T#830 also keeps gripper transitions apart from joint motion.
    outs = _chunks(offset=0.05)
    for i, c in enumerate(outs):
        c[:, 2] = float(i % 2)  # open for one chunk, closed for the next
    got = chunk_jumps(outs)
    assert got["worst"]["index"] == 1 and got["worst"]["ratio"] < 4  # the arm's own largest jump
    assert [d["on_off"] for d in got["per_dimension"]] == [False, False, True]
    only = chunk_jumps([c[:, 2:] for c in outs])
    assert only["checked"] is False and "on/off" in only["reason"]


def test_the_outputs_name_the_on_off_action_they_did_not_judge(tmp_path, capsys):
    def behave(obs, _i):
        t = round(float(obs["t"][0]))
        c = _path(t)
        c[:, 2] = float(t // H % 2)
        return 200, {"actions": c.tolist()}

    srv, url = _http_server(behave)
    argv = ["check-server", url, "--obs", _episode(tmp_path), "--max-boundary-jump", "3"]
    try:
        assert main(argv) == 0
        assert "on/off, not judged: dimension 2" in capsys.readouterr().out
        assert main([*argv, "--markdown"]) == 0
        card = capsys.readouterr().out
        assert "on/off actions (dimension 2)" in card.split("Not checked:")[1]
    finally:
        srv.shutdown()

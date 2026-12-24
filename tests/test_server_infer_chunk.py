"""Tester: with --fps but no --chunk-size, relia check-server (and guard --server) takes the
chunk horizon from the server's own reply, says so, and refuses replies that carry no horizon."""

import json
import time

import numpy as np
import pytest
from test_guard import _child
from test_server_check import _http_server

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


def _chunk(shape):
    """A server whose actions have SHAPE and follow the observed state."""

    def behave(obs, _i):
        s = float(np.sum(obs["state"]))
        return 200, {"actions": (np.full(shape, s) + np.arange(shape[-1]) * 0.1).tolist()}

    return behave


def _run(capsys, *argv):
    code = main(["check-server", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_fps_alone_takes_the_horizon_from_the_reply(serve, capsys):
    url = serve(_chunk((16, 7)))
    code, got = _run(capsys, url, "--n", "4", "--fps", "50")
    assert code == 0, got
    assert got["deadline_ms"] == pytest.approx(320.0)
    assert got["chunk_size"] == 16 and got["chunk_size_from"] == "server reply"
    assert got["fps"] == 50
    assert main(["check-server", url, "--n", "4", "--fps", "50"]) == 0
    out = capsys.readouterr().out
    assert "deadline: 320.0 ms" in out
    assert "16 actions per chunk, taken from the server's reply" in out
    assert "--chunk-size" in out  # how to say the robot plays fewer
    assert main(["check-server", url, "--n", "4", "--fps", "50", "--markdown"]) == 0
    card = capsys.readouterr().out
    assert "320.0 ms" in card and "taken from the server's reply" in card


def test_a_batch_of_one_reply_gives_its_middle_axis(serve, capsys):
    code, got = _run(capsys, serve(_chunk((1, 10, 7))), "--n", "3", "--fps", "20")
    assert code == 0, got
    assert got["chunk_size"] == 10 and got["deadline_ms"] == pytest.approx(500.0)


def test_an_explicit_chunk_size_wins(serve, capsys):
    code, got = _run(capsys, serve(_chunk((16, 7))), "--n", "3", "--fps", "50",
                     "--chunk-size", "8")  # fmt: skip
    assert code == 0, got
    assert got["deadline_ms"] == pytest.approx(160.0)
    assert got["chunk_size"] == 8 and got["chunk_size_from"] == "given"


def test_deadline_ms_alone_records_no_chunk(serve, capsys):
    code, got = _run(capsys, serve(_chunk((16, 7))), "--n", "3", "--deadline-ms", "900")
    assert code == 0, got
    assert got["chunk_size"] is None and got["chunk_size_from"] is None


@pytest.mark.parametrize("shape", [(7,), (2, 16, 7), (1, 1, 16, 7)])
def test_a_reply_without_one_horizon_exits_2(serve, capsys, shape):
    code, got = _run(capsys, serve(_chunk(shape)), "--n", "3", "--fps", "50")
    assert code == 2, got
    assert "--chunk-size" in got["error"] and "--deadline-ms" in got["error"]
    assert "--obs" not in got["error"]  # not the synthetic-observation hint
    assert main(["check-server", serve(_chunk(shape)), "--n", "3", "--fps", "50"]) == 2
    assert "--chunk-size" in capsys.readouterr().err


def test_a_changing_shape_fails_and_leaves_the_deadline_unchecked(serve, capsys):
    def behave(obs, i):
        return _chunk((16, 7) if i % 2 else (8, 7))(obs, i)

    code, got = _run(capsys, serve(behave), "--n", "4", "--fps", "50")
    assert code == 1, got
    assert got["deadline_ms"] is None and got["chunk_size"] is None
    assert any("shape changes" in p for p in got["problems"])
    main(["check-server", serve(behave), "--n", "4", "--fps", "50"])
    assert "not checked: the chunk size could not be taken" in capsys.readouterr().out


def test_an_inferred_deadline_still_fails_a_slow_server(serve, capsys):
    def slow(obs, i):
        time.sleep(0.06)
        return _chunk((1, 6))(obs, i)  # one action per call: 20 ms at 50 fps

    code, got = _run(capsys, serve(slow), "--n", "3", "--warmup", "0", "--fps", "50")
    assert code == 1, got
    assert got["deadline_ms"] == pytest.approx(20.0) and got["chunk_size"] == 1
    assert any("deadline" in p for p in got["problems"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--chunk-size", "10"],
        ["--fps", "30", "--deadline-ms", "5"],
        ["--fps", "0"],
        ["--fps", "-3"],
    ],
)
def test_options_still_refused(capsys, argv):
    code, got = _run(capsys, "http://127.0.0.1:9/act", *argv)
    assert code == 2 and got["error"], got


def test_guard_with_fps_alone(serve, capsys, tmp_path):
    mark, cmd = _child(tmp_path)
    url = serve(_chunk((16, 7)))
    code = main(["guard", "--server", url, "--server-n", "3", "--fps", "50", *cmd])
    out = capsys.readouterr().out
    assert code == 0 and mark.exists(), out
    assert "deadline: 320.0 ms" in out and "taken from the server's reply" in out
    assert "pass --chunk-size)" in out and "--server-chunk-size" not in out  # guard's own flag


def test_guard_with_fps_alone_blocks_a_reply_without_horizon(serve, capsys, tmp_path):
    mark, cmd = _child(tmp_path)
    code = main(["guard", "--server", serve(_chunk((7,))), "--server-n", "3", "--fps", "50",
                 *cmd])  # fmt: skip
    assert code == 2 and not mark.exists()
    assert "--chunk-size" in capsys.readouterr().err


def test_guard_snapshot_keeps_the_inferred_deadline(serve, capsys, tmp_path):
    url = serve(_chunk((16, 7)))
    ref = tmp_path / "ref"
    assert main(["guard", "--save-ref", str(ref), "--server", url, "--server-n", "3",
                 "--fps", "50"]) == 0  # fmt: skip
    capsys.readouterr()
    saved = json.loads(next(ref.glob("*.json")).read_text())["server"]
    assert saved["deadline_ms"] == pytest.approx(320.0)

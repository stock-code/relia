"""Tester: check-server --stats (and guard --server-stats) holds a policy server's actions to
the training data's action stats: the action width must match the dataset's, and actions far
outside the training range (a missing denormalization, degrees for radians) fail before the
arm moves. LeRobot stats.json, OpenPI norm_stats.json (padded) and GR00T stats + modality."""

import json

import pytest
from test_guard import _child
from test_server_check import _good, _http_server

from relia.checks import dataset_stats
from relia.cli import main

LO, HI = [-1.0] * 6, [1.0] * 6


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


def _lerobot(tmp_path, lo=LO, hi=HI, names=None):
    meta = tmp_path / "ds" / "meta"
    meta.mkdir(parents=True)
    names = names or [f"joint{i}" for i in range(len(lo))]
    info = {"features": {"action": {"dtype": "float32", "shape": [len(lo)], "names": names}}}
    (meta / "info.json").write_text(json.dumps(info))
    st = {"action": {"min": lo, "max": hi, "mean": [0.0] * len(lo), "std": [0.5] * len(lo)}}
    (meta / "stats.json").write_text(json.dumps(st))
    return str(tmp_path / "ds")


def _openpi(tmp_path, width=6, pad=26):
    st = {"mean": [0.0] * width + [0.0] * pad, "std": [0.5] * width + [0.0] * pad,
          "q01": [-1.0] * width + [0.0] * pad, "q99": [1.0] * width + [0.0] * pad}  # fmt: skip
    f = tmp_path / "norm_stats.json"
    f.write_text(json.dumps({"norm_stats": {"state": st, "actions": st}}))
    return str(f)


def _groot(tmp_path):
    meta = tmp_path / "g" / "meta"
    meta.mkdir(parents=True)
    st = {"min": [-1.0] * 7, "max": [1.0] * 7, "mean": [0.0] * 7, "std": [0.5] * 7}
    (meta / "stats.json").write_text(json.dumps({"action": st, "observation.state": st}))
    modality = {
        "state": {"arm": {"start": 0, "end": 7}},
        "action": {"arm": {"start": 0, "end": 5}, "gripper": {"start": 6, "end": 7}},
    }
    (meta / "modality.json").write_text(json.dumps(modality))  # fmt: skip
    return str(tmp_path / "g")


def _scaled(k):
    def behave(obs, i):
        status, body = _good(obs, i)
        return status, {"actions": [[v * k for v in row] for row in body["actions"]]}

    return behave


def _run(capsys, *argv):
    code = main(["check-server", *argv, "--n", "4", "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_action_bounds_read_each_stats_format(tmp_path):
    b = dataset_stats.action_bounds(_lerobot(tmp_path))
    assert b["lo"] == LO and b["hi"] == HI and b["names"][0] == "joint0"
    b = dataset_stats.action_bounds(_openpi(tmp_path))  # padding to 32 dropped
    assert len(b["lo"]) == 6 and b["lo"][0] == -1.0 and b["format"] == "openpi"
    b = dataset_stats.action_bounds(_groot(tmp_path))  # the slices the server sends, in order
    assert len(b["lo"]) == 6 and b["names"] == [*(f"action.arm[{i}]" for i in range(5)),
                                                "action.gripper[6]"]  # fmt: skip


def test_mean_and_std_stand_in_when_there_is_no_range(tmp_path):
    f = tmp_path / "norm_stats.json"
    st = {"mean": [1.0, 0.0], "std": [0.1, 2.0]}
    f.write_text(json.dumps({"norm_stats": {"actions": st}}))
    b = dataset_stats.action_bounds(str(f))
    assert b["lo"] == pytest.approx([0.5, -10.0]) and b["hi"] == pytest.approx([1.5, 10.0])
    assert "mean" in b["from"]


@pytest.mark.parametrize("fmt", ["lerobot", "openpi"])
def test_actions_inside_the_training_range_pass(serve, capsys, tmp_path, fmt):
    stats = _lerobot(tmp_path) if fmt == "lerobot" else _openpi(tmp_path)
    code, got = _run(capsys, serve(_good), "--stats", stats)
    assert code == 0 and got["verdict"] == "ok", got
    ab = got["action_bounds"]
    assert ab["ok"] and ab["expected_dim"] == ab["got_dim"] == 6 and ab["out_of_range"] == []


def test_a_wrong_action_width_fails(serve, capsys, tmp_path):
    code, got = _run(capsys, serve(_good), "--stats", _lerobot(tmp_path, [-1.0] * 7, [1.0] * 7))
    assert code == 1 and got["action_bounds"]["got_dim"] == 6
    assert any("6 values per action" in p and "7" in p for p in got["problems"]), got


def test_actions_far_outside_the_training_range_fail_naming_the_joint(serve, capsys, tmp_path):
    code, got = _run(capsys, serve(_scaled(57.3)), "--stats", _lerobot(tmp_path))  # degrees
    assert code == 1, got
    worst = got["action_bounds"]["out_of_range"][0]
    assert worst["name"].startswith("joint") and worst["got_max"] > 10
    assert any("outside the training range" in p and worst["name"] in p for p in got["problems"])
    main(["check-server", serve(_scaled(57.3)), "--n", "4", "--stats", _lerobot(tmp_path / "t")])
    out = capsys.readouterr().out
    assert "action range:" in out and "synthetic" in out


def test_a_small_overshoot_is_within_the_margin(serve, capsys, tmp_path):
    def edge(obs, i):  # 1.2 on a [-1, 1] joint: 10% of the span past the edge
        return 200, {"actions": [[1.2 - 0.01 * i] * 6] * 4}

    code, got = _run(capsys, serve(edge), "--stats", _lerobot(tmp_path))
    assert code == 0, got
    code, got = _run(capsys, serve(edge), "--stats", _lerobot(tmp_path / "m"),
                     "--stats-margin", "0")  # fmt: skip
    assert code == 1, got


@pytest.mark.parametrize("stats", ["missing", "no-action"], ids=["unreadable", "no action stats"])
def test_unusable_stats_exit_2(serve, capsys, tmp_path, stats):
    path = str(tmp_path / "nope")
    if stats == "no-action":
        f = tmp_path / "norm_stats.json"
        f.write_text(json.dumps({"norm_stats": {"state": {"mean": [0.0], "std": [1.0]}}}))
        path = str(f)
    code = main(["check-server", serve(_good), "--n", "4", "--stats", path])
    err = capsys.readouterr().err
    assert code == 2 and "--stats" in err, err


def test_guard_server_stats_blocks_the_command(serve, capsys, tmp_path):
    mark, cmd = _child(tmp_path)
    code = main(["guard", "--server", serve(_scaled(57.3)), "--server-n", "3",
                 "--server-stats", _lerobot(tmp_path), *cmd])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1 and not mark.exists(), out
    assert "outside the training range" in out
    (tmp_path / "ok").mkdir()
    mark2, cmd2 = _child(tmp_path / "ok")
    assert main(["guard", "--server", serve(_good), "--server-n", "3",
                 "--server-stats", _lerobot(tmp_path / "ok2"), *cmd2]) == 0  # fmt: skip
    assert mark2.exists()


def test_server_stats_without_server_exits_2(capsys, tmp_path):
    assert main(["guard", "--server-stats", _lerobot(tmp_path), "--", "true"]) == 2
    assert "--server" in capsys.readouterr().err


def test_a_dimension_constant_in_training_allows_a_little_noise(serve, capsys, tmp_path):
    lo, hi = [-1.0] * 5 + [0.0], [1.0] * 5 + [0.0]  # the last joint never moved in the demos

    def near(obs, i):
        status, body = _good(obs, i)
        return status, {"actions": [[*row[:5], 0.003] for row in body["actions"]]}

    code, got = _run(capsys, serve(near), "--stats", _lerobot(tmp_path, lo, hi))
    assert code == 0, got
    code, got = _run(capsys, serve(_scaled(57.3)), "--stats", _lerobot(tmp_path / "d", lo, hi))
    assert code == 1, got


class _Fake:
    """A transport that answers with fixed actions and reports GR00T's action keys."""

    name = "groot-zmq"

    def __init__(self, keys, width):
        self.metadata, self.width, self.i = {"action_keys": keys}, width, 0

    def infer(self, obs):
        self.i += 1
        return {"actions": [[0.1 * self.i] * self.width] * 4}

    def close(self):
        pass


def test_groot_bounds_follow_the_action_keys_the_server_sends(tmp_path):
    from relia.checks import server_check

    meta = tmp_path / "g" / "meta"
    meta.mkdir(parents=True)
    st = {"min": [-1.0] * 6 + [-50.0, -50.0], "max": [1.0] * 6 + [50.0, 50.0]}
    (meta / "stats.json").write_text(json.dumps({"action": st}))
    modality = {"action": {"base": {"start": 6, "end": 8}, "arm": {"start": 0, "end": 5},
                           "gripper": {"start": 5, "end": 6}}}  # fmt: skip
    (meta / "modality.json").write_text(json.dumps(modality))
    bounds = dataset_stats.action_bounds(str(tmp_path / "g"))
    # the model predicts arm and gripper only, in its own order: 6 values, no base
    rep = server_check.run("zmq://x:1", n=3, bounds=bounds, transport=_Fake(["arm", "gripper"], 6))
    ab = rep["action_bounds"]
    assert ab["ok"] and ab["expected_dim"] == 6, rep
    assert rep["verdict"] == "ok", rep
    rep = server_check.run("zmq://x:1", n=3, bounds=bounds,
                           transport=_Fake(["action.gripper", "action.arm"], 6))  # fmt: skip
    assert rep["action_bounds"]["names"][0] == "action.gripper[5]", rep

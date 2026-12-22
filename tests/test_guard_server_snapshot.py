"""Tester: relia guard --save-ref DIR --server URL keeps the policy server's contract (protocol,
action shape, GR00T action keys, metadata, p95 latency, deadline) in snapshot.json, and
--ref DIR --server URL blocks the session when that contract changed."""

import json

import pytest
from test_guard import _child
from test_guard_server import serve  # noqa: F401  (fixture)
from test_server_check import _good

from relia.checks import server_check
from relia.cli import main


def _report(**over):
    rep = {
        "url": "zmq://gpu:5555", "transport": "gr00t-zmq",
        "server_metadata": {"action_keys": ["action.arm", "action.gripper"], "ckpt": "a"},
        "calls": 8, "warmup": 2,
        "latency_ms": {"p50": 20.0, "p95": 30.0, "p99": 31.0, "max": 32.0},
        "deadline_ms": over.pop("deadline_ms", None), "action_shape": [16, 7],
        "distinct_outputs": 8, "sensitivity_checked": True, "synthetic_probe": True,
        "verdict": "ok", "problems": [],
    }  # fmt: skip
    for k, v in over.items():
        if k in ("action_keys", "ckpt"):
            rep["server_metadata"][k] = v
        elif k == "p95":
            rep["latency_ms"]["p95"] = v
        else:
            rep[k] = v
    return rep


@pytest.fixture
def fake(monkeypatch):
    """server_check.run replaced by a report we set; records each call's deadline."""
    state = {"rep": _report(), "deadlines": []}

    def run(url, **kw):
        state["deadlines"].append(kw.get("deadline_ms"))
        return {**json.loads(json.dumps(state["rep"])), "deadline_ms": kw.get("deadline_ms")}

    monkeypatch.setattr(server_check, "run", run)
    return state


def _save(tmp_path, *extra):
    d = tmp_path / "snap"
    return d, main(["guard", "--save-ref", str(d), "--server", "zmq://gpu:5555", *extra])


def test_save_keeps_the_server_contract(fake, tmp_path, capsys):
    d, code = _save(tmp_path, "--deadline-ms", "100")
    assert code == 0, capsys.readouterr()
    s = json.loads((d / "snapshot.json").read_text())["server"]
    assert s["protocol"] == "gr00t-zmq" and s["action_shape"] == [16, 7]
    assert s["action_keys"] == ["action.arm", "action.gripper"]
    assert s["p95_ms"] == 30.0 and s["deadline_ms"] == 100.0
    assert s["server_metadata"]["ckpt"] == "a"
    assert "server" in capsys.readouterr().out


def test_an_unhealthy_server_writes_nothing(fake, tmp_path, capsys):
    fake["rep"] = _report(verdict="failed", problems=["3 of 8 replies have NaN or Inf actions"])
    d, code = _save(tmp_path)
    assert code == 2 and not (d / "snapshot.json").exists()
    assert "NaN" in capsys.readouterr().err


def test_an_unreachable_server_writes_nothing(tmp_path, capsys):
    d = tmp_path / "snap"
    code = main(["guard", "--save-ref", str(d), "--server", "http://127.0.0.1:9/act",
                 "--server-timeout", "0.5"])  # fmt: skip
    assert code == 2 and not (d / "snapshot.json").exists()


def test_the_token_is_never_written(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RELIA_SERVER_TOKEN", "s3cret-token-value")
    fake["rep"]["server_metadata"]["echo"] = "auth s3cret-token-value"
    d, code = _save(tmp_path)
    assert code == 0
    assert "s3cret-token-value" not in (d / "snapshot.json").read_text()
    assert "s3cret-token-value" not in "".join(capsys.readouterr())


def _check(tmp_path, capsys, *extra):
    (tmp_path / "run").mkdir(exist_ok=True)
    mark, cmd = _child(tmp_path / "run")
    mark.unlink(missing_ok=True)
    code = main(["guard", "--ref", str(tmp_path / "snap"), "--server", "zmq://gpu:5555",
                 "--json", *extra, *cmd])  # fmt: skip
    out = capsys.readouterr().out
    return code, mark.exists(), (json.loads(out) if out.startswith("{") else out)


def test_same_contract_starts_the_command(fake, tmp_path, capsys):
    _save(tmp_path)
    capsys.readouterr()
    code, started, _ = _check(tmp_path, capsys)
    assert code == 0 and started


@pytest.mark.parametrize("change", [{"action_shape": [16, 6]},
                                    {"action_keys": ["action.gripper", "action.arm"]},
                                    {"transport": "openpi-websocket"}])  # fmt: skip
def test_a_changed_contract_blocks_the_command(fake, tmp_path, capsys, change):
    _save(tmp_path)
    capsys.readouterr()
    fake["rep"] = _report(**change)
    code, started, got = _check(tmp_path, capsys)
    assert code == 1 and not started
    srv = next(c for c in got["checks"] if c["check"] == "server")
    assert not srv["ok"] and any(x["blocking"] for x in srv["server_diff"])


def test_metadata_and_latency_changes_are_reported_not_blocking(fake, tmp_path, capsys):
    _save(tmp_path)
    capsys.readouterr()
    fake["rep"] = _report(ckpt="b", p95=90.0)
    code, started, _ = _check(tmp_path, capsys)
    assert code == 0 and started
    code = main(["guard", "--ref", str(tmp_path / "snap"), "--server", "zmq://gpu:5555",
                 "--json"])  # fmt: skip  # no command: the checks print as JSON
    got = json.loads(capsys.readouterr().out)
    assert code == 0
    srv = next(c for c in got["checks"] if c["check"] == "server")
    assert srv["baseline_p95_ms"] == 30.0
    fields = {x["field"]: x for x in srv["server_diff"]}
    assert (
        fields["server_metadata.ckpt"]["now"] == "b"
        and not fields["server_metadata.ckpt"]["blocking"]
    )
    assert any("p95" in line and "30.0" in line for line in srv["lines"])


def test_the_saved_deadline_is_reused_unless_overridden(fake, tmp_path, capsys):
    _save(tmp_path, "--deadline-ms", "100")
    capsys.readouterr()
    _check(tmp_path, capsys)
    assert fake["deadlines"][-1] == 100.0
    _check(tmp_path, capsys, "--deadline-ms", "40")
    assert fake["deadlines"][-1] == 40.0


def test_snapshots_without_a_server_are_unchanged(fake, tmp_path, capsys):
    from test_guard import _cals

    cal, _ = _cals(tmp_path)
    d = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(d), "--calibration", str(cal)]) == 0
    assert "server" not in json.loads((d / "snapshot.json").read_text())
    capsys.readouterr()
    code, started, _ = _check(tmp_path, capsys)  # --server on a snapshot without one: no compare
    assert code == 0 and started


def test_a_real_http_server_round_trip(serve, tmp_path, capsys):  # noqa: F811
    url = serve(_good)
    d = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(d), "--server", url, "--server-n", "3"]) == 0
    s = json.loads((d / "snapshot.json").read_text())["server"]
    assert s["protocol"] and s["action_shape"] == [4, 6] and s["p95_ms"] > 0

"""Tester: relia guard runs the pre-run checks and starts the session only when they pass."""

import json
import subprocess
import sys

import numpy as np
import pytest
from test_calibration import _cal
from test_view_check import scene

from relia.cli import main
from relia.perturb import perturb_image


def _child(tmp_path, code=0):
    """A command that leaves a sentinel file when it runs and exits with `code`."""
    mark = tmp_path / "ran"
    py = f"import pathlib, sys; pathlib.Path({str(mark)!r}).write_text('x'); sys.exit({code})"
    return mark, ["--", sys.executable, "-c", py]


def _cals(tmp_path):
    ok, bad = tmp_path / "ok.json", tmp_path / "bad.json"
    ok.write_text(json.dumps(_cal()))
    bad.write_text(json.dumps(_cal(short_deg=30)))
    return str(ok), str(bad)


def _frames(tmp_path, **perturb):
    ref = scene()
    live = ref
    for axis, params in perturb.items():
        live = perturb_image(live, axis, params, None)
    r, f = tmp_path / "ref.npy", tmp_path / "live.npy"
    np.save(r, ref)
    np.save(f, live)
    return str(r), str(f)


def test_passing_checks_run_the_command_and_return_its_exit_code(tmp_path):
    ok, _ = _cals(tmp_path)
    for code in (0, 3):
        mark, cmd = _child(tmp_path, code)
        assert main(["guard", "--calibration", ok, *cmd]) == code
        assert mark.exists()
        mark.unlink()


def test_a_failing_check_blocks_the_command(tmp_path, capsys):
    _, bad = _cals(tmp_path)
    mark, cmd = _child(tmp_path)
    assert main(["guard", "--calibration", bad, *cmd]) == 1
    assert not mark.exists()
    out = capsys.readouterr().out
    assert "shoulder_lift" in out and "not started" in out


def test_force_runs_the_command_anyway_and_says_so(tmp_path, capsys):
    _, bad = _cals(tmp_path)
    mark, cmd = _child(tmp_path)
    assert main(["guard", "--calibration", bad, "--force", *cmd]) == 0
    assert mark.exists()
    assert "--force" in capsys.readouterr().out


def test_a_moved_or_darker_camera_blocks_and_an_unmoved_one_passes(tmp_path):
    for perturb, want in (
        ({}, 0),
        ({"camera_shift": {"dx": 0.08}}, 1),
        ({"brightness": {"factor": 0.5}}, 1),
    ):
        ref, live = _frames(tmp_path, **perturb)
        mark, cmd = _child(tmp_path)
        assert main(["guard", "--ref-image", ref, "--live-image", live, *cmd]) == want, perturb
        assert mark.exists() == (want == 0)
        mark.unlink(missing_ok=True)


def test_without_a_command_it_is_a_gate(tmp_path):
    ok, bad = _cals(tmp_path)
    assert main(["guard", "--calibration", ok]) == 0
    assert main(["guard", "--calibration", bad]) == 1


def test_json_names_each_check(tmp_path, capsys):
    ok, _ = _cals(tmp_path)
    ref, live = _frames(tmp_path, camera_shift={"dx": 0.08})
    assert main(["guard", "--calibration", ok, "--ref-image", ref, "--live-image", live,
                 "--json"]) == 1  # fmt: skip
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == "blocked" and got["exit_code"] == 1
    assert {c["check"]: c["ok"] for c in got["checks"]} == {"calibration": True, "view": False}


@pytest.mark.parametrize("json_out", [False, True])
def test_bad_input_exits_2_without_a_traceback(tmp_path, capsys, json_out):
    junk = tmp_path / "junk.json"
    junk.write_text("{not json")
    ref, _ = _frames(tmp_path)
    mark, cmd = _child(tmp_path)
    extra = ["--json"] if json_out else []
    for argv in (
        ["guard", *extra, *cmd],  # no check asked for
        ["guard", "--calibration", str(junk), *extra, *cmd],
        ["guard", "--calibration", str(tmp_path / "missing.json"), *extra, *cmd],
        ["guard", "--ref-image", ref, *extra, *cmd],  # no live frame
        ["guard", "--ref-image", ref, "--live-image", str(tmp_path / "nope.npy"), *extra, *cmd],
    ):
        assert main(argv) == 2, argv
        out, err = capsys.readouterr()
        assert "Traceback" not in out + err
        if json_out:
            assert json.loads(out)["exit_code"] == 2
    assert not mark.exists()


def test_a_missing_command_exits_2(tmp_path):
    ok, _ = _cals(tmp_path)
    assert main(["guard", "--calibration", ok, "--", "relia-no-such-command-xyz"]) == 2


def test_png_frames_are_read_too(tmp_path):
    image = pytest.importorskip("PIL.Image")
    ref = scene()
    moved = perturb_image(ref, "camera_shift", {"dx": 0.08}, None)
    r, f = tmp_path / "ref.png", tmp_path / "live.png"
    image.fromarray(ref).save(r)
    image.fromarray(moved).save(f)
    assert main(["guard", "--ref-image", str(r), "--live-image", str(f)]) == 1


def test_image_and_calibration_checks_import_neither_torch_nor_lerobot(tmp_path):
    ok, _ = _cals(tmp_path)
    ref, live = _frames(tmp_path)
    code = (
        "import sys; from relia.cli import main; "
        f"rc = main(['guard', '--calibration', {ok!r}, '--ref-image', {ref!r}, "
        f"'--live-image', {live!r}]); "
        "bad = [m for m in ('torch', 'lerobot') if m in sys.modules]; "
        "print(rc, bad); sys.exit(0 if rc == 0 and not bad else 1)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

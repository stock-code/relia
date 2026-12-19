"""Tester: relia guard runs the pre-run checks and starts the session only when they pass."""

import json
import subprocess
import sys

import numpy as np
import pytest
from test_calibration import _cal
from test_view_check import scene

from relia.cli import main
from relia.sim.perturb import perturb_image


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


def test_calibration_ref_blocks_a_recalibrated_arm(tmp_path, capsys):
    from test_calibration import _shift

    rec = tmp_path / "recorded.json"
    rec.write_text(json.dumps(_cal()))
    cur = tmp_path / "current.json"
    cur.write_text(json.dumps(_shift(_cal(), "shoulder_pan", {"range_min": 20, "range_max": 20})))
    mark, child = _child(tmp_path)
    args = ["guard", "--calibration", str(cur), "--calibration-ref", str(rec)]
    assert main([*args, *child]) == 1 and not mark.exists()
    assert "shoulder_pan" in capsys.readouterr().out
    assert main(["guard", "--calibration", str(rec), "--calibration-ref", str(rec), *child]) == 0
    assert mark.exists()
    assert main(["guard", "--calibration-ref", str(rec), "--", "true"]) == 2


def test_a_camera_that_fails_exits_2_with_json(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")

    class NoCamera:
        def __init__(self, source):
            pass

        def isOpened(self):
            return False

        def read(self):
            return False, None

        def set(self, *a):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", NoCamera)
    ref, _ = _frames(tmp_path)
    assert main(["guard", "--ref-image", ref, "--capture", "0", "--json"]) == 2
    got = json.loads(capsys.readouterr().out)
    assert got["exit_code"] == 2 and "could not open camera 0" in got["error"]


def test_a_live_frame_of_another_size_is_resized_not_refused(tmp_path, capsys):
    ref = scene()
    r, f, g = tmp_path / "ref.npy", tmp_path / "big.npy", tmp_path / "wide.npy"
    np.save(r, ref)
    np.save(f, ref.repeat(2, axis=0).repeat(2, axis=1))  # same view, twice the size
    np.save(g, ref.repeat(2, axis=1))  # same view, stretched sideways
    assert main(["guard", "--ref-image", str(r), "--live-image", str(f)]) == 0
    assert "resized" in capsys.readouterr().out
    main(["guard", "--ref-image", str(r), "--live-image", str(g)])
    assert "another shape" in capsys.readouterr().out


def test_an_rgba_reference_is_read(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    ref = scene()
    rgba = np.dstack([ref, np.full(ref.shape[:2], 255, np.uint8)])
    Image.fromarray(rgba, "RGBA").save(tmp_path / "ref.png")
    np.save(tmp_path / "ref4.npy", rgba)
    np.save(tmp_path / "live.npy", ref)
    for r in ("ref.png", "ref4.npy"):
        assert main(["guard", "--ref-image", str(tmp_path / r),
                     "--live-image", str(tmp_path / "live.npy")]) == 0  # fmt: skip


def test_flags_after_the_double_dash_go_to_the_command_untouched(tmp_path):
    ok, _ = _cals(tmp_path)
    out = tmp_path / "argv.json"
    py = f"import json, sys; json.dump(sys.argv[1:], open({str(out)!r}, 'w'))"
    flags = ["--policy.path=foo", "--policy", "bar", "--camera=0", "--force", "--tolerance", "9",
             "--json", "--", "x"]  # fmt: skip
    assert main(["guard", "--calibration", ok, "--", sys.executable, "-c", py, *flags]) == 0
    assert json.loads(out.read_text()) == flags


def test_the_camera_waits_for_exposure_to_settle():
    from relia.checks.camera import settled_frame as _settled_frame

    t = [0.0]
    levels = iter([10, 30, 60, 90, 110, 120, 125, 128] + [130] * 100)

    def read():
        t[0] += 0.05
        return True, np.full((4, 4, 3), next(levels), np.uint8)

    frame = _settled_frame(read, 1.5, clock=lambda: t[0])
    assert frame.mean() == 130  # not the dark first frames
    assert t[0] < 1.0  # and stops once it is steady, before the time limit

    def dead():
        t[0] += 0.05
        return False, None

    assert _settled_frame(dead, 1.5, clock=lambda: t[0]) is None

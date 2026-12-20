"""Tester: relia guard with several named cameras: --capture NAME=SOURCE (an OpenCV index, a
device, or a saved frame) in --save-ref and --ref; each camera is checked against its own
reference frame, and one moved or covered camera blocks the command."""

import json
import sys

import numpy as np
from test_calibration import _cal
from test_view_check import scene

from relia.cli import main
from relia.sim.perturb import perturb_image


def _frame(tmp_path, name, **perturb):
    img = scene()
    for axis, params in perturb.items():
        img = perturb_image(img, axis, params, None)
    p = tmp_path / f"{name}.npy"
    np.save(p, img)
    return str(p)


def _child(tmp_path):
    mark = tmp_path / "ran"
    return mark, [
        "--",
        sys.executable,
        "-c",
        f"import pathlib; pathlib.Path({str(mark)!r}).write_text('x')",
    ]


def _snap(tmp_path):
    front, wrist = _frame(tmp_path, "front"), _frame(tmp_path, "wrist")
    snap = tmp_path / "snap"
    argv = ["guard", "--save-ref", str(snap), "--capture", f"front={front}",
            "--capture", f"wrist={wrist}", "--json"]  # fmt: skip
    return snap, argv, front, wrist


def test_save_ref_keeps_one_frame_per_named_camera(tmp_path, capsys):
    snap, argv, _, _ = _snap(tmp_path)
    assert main(argv) == 0
    meta = json.loads((snap / "snapshot.json").read_text())
    assert sorted(meta["cameras"]) == ["front", "wrist"]
    assert (snap / "ref_front.npy").exists() and (snap / "ref_wrist.npy").exists()


def test_ref_checks_every_camera_and_passes(tmp_path, capsys):
    snap, argv, front, wrist = _snap(tmp_path)
    main(argv)
    capsys.readouterr()
    mark, child = _child(tmp_path)
    code = main(["guard", "--ref", str(snap), "--capture", f"front={front}",
                 "--capture", f"wrist={wrist}", *child])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and mark.exists()
    assert "view (front): ok" in out and "view (wrist): ok" in out


def test_one_moved_camera_blocks_and_is_named(tmp_path, capsys):
    snap, argv, front, _ = _snap(tmp_path)
    main(argv)
    capsys.readouterr()
    moved = _frame(tmp_path, "moved", camera_shift={"dx": 0.08})
    mark, child = _child(tmp_path)
    code = main(["guard", "--ref", str(snap), "--capture", f"front={front}",
                 "--capture", f"wrist={moved}", "--json", *child])  # fmt: skip
    d = json.loads(capsys.readouterr().out)
    assert code == 1 and not mark.exists()
    assert d["failed"] == ["view (wrist)"]


def test_a_covered_camera_saves_nothing(tmp_path, capsys):
    front = _frame(tmp_path, "front")
    dark = tmp_path / "dark.npy"
    np.save(dark, np.zeros((64, 64, 3), np.uint8))
    snap = tmp_path / "snap"
    code = main(["guard", "--save-ref", str(snap), "--capture", f"front={front}",
                 "--capture", f"wrist={dark}"])  # fmt: skip
    assert code == 2 and not snap.exists()
    assert "wrist" in capsys.readouterr().err


def test_camera_names_must_match_the_snapshot(tmp_path, capsys):
    snap, argv, front, _ = _snap(tmp_path)
    main(argv)
    capsys.readouterr()
    code = main(["guard", "--ref", str(snap), "--capture", f"front={front}",
                 "--capture", f"side={front}"])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 2 and "front, wrist" in err and "front, side" in err


def test_named_and_unnamed_or_repeated_captures_are_refused(tmp_path, capsys):
    f = _frame(tmp_path, "f")
    for extra in (["--capture", "0", "--capture", f"wrist={f}"],
                  ["--capture", "0", "--capture", "1"],
                  ["--capture", f"a={f}", "--capture", f"a={f}"]):  # fmt: skip
        assert main(["guard", "--save-ref", str(tmp_path / "s"), *extra]) == 2


def test_named_cameras_against_an_old_one_camera_snapshot_are_refused(tmp_path, capsys):
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps(_cal()))
    f = _frame(tmp_path, "f")
    snap = tmp_path / "old"
    assert main(["guard", "--save-ref", str(snap), "--live-image", f]) == 0
    capsys.readouterr()
    assert main(["guard", "--ref", str(snap), "--capture", f"front={f}"]) == 2
    assert "one camera" in capsys.readouterr().err


def test_old_single_camera_snapshot_still_works(tmp_path, capsys):
    f = _frame(tmp_path, "f")
    snap = tmp_path / "old"
    assert main(["guard", "--save-ref", str(snap), "--live-image", f]) == 0
    assert main(["guard", "--ref", str(snap), "--live-image", f]) == 0


def test_a_camera_name_that_is_not_a_plain_word_is_refused(tmp_path, capsys):
    f = _frame(tmp_path, "f")
    snap = tmp_path / "snap"
    for bad in ("cam/left", "../x", "a b"):
        assert main(["guard", "--save-ref", str(snap), "--capture", f"{bad}={f}"]) == 2
        assert "letters, digits" in capsys.readouterr().err
    assert not snap.exists() and not (tmp_path / "x.npy").exists()

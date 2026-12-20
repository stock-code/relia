"""Tester: the camera checks run with OpenCV alone (#48), and the install hint names the
[camera] extra. Neither OpenCV nor Pillow is a core dependency, so both are stubbed here."""

import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest
from test_view_check import scene

from relia.cli import main

ROOT = Path(__file__).resolve().parents[1]


def no_pillow(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)  # `from PIL import Image` now fails


def fake_cv2(monkeypatch, images=None):
    """OpenCV's image calls, BGR like the real one; `images` maps a path to its BGR pixels."""
    images = {} if images is None else images
    calls = []

    def imread(path, flags=None):
        calls.append(("imread", path))
        return images.get(str(path))

    def imwrite(path, img):
        calls.append(("imwrite", str(path), img.copy()))
        Path(path).write_bytes(b"png")
        return True

    def resize(img, size, interpolation=None):
        calls.append(("resize", size))
        rows = (np.arange(size[1]) * img.shape[0] / size[1]).astype(int)
        cols = (np.arange(size[0]) * img.shape[1] / size[0]).astype(int)
        return img[rows][:, cols]

    cv2 = types.SimpleNamespace(
        imread=imread, imwrite=imwrite, resize=resize, IMREAD_COLOR=1, INTER_LINEAR=1
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    return calls


def test_pyproject_has_a_camera_extra_and_keeps_core_numpy_only():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    camera = project["optional-dependencies"]["camera"]
    assert any(d.startswith("opencv-python") for d in camera)
    assert any(d.startswith("pillow") for d in camera)
    assert not any(d.lower().startswith(("opencv", "pillow")) for d in project["dependencies"])


def test_a_png_is_read_with_opencv_when_pillow_is_missing(tmp_path, monkeypatch):
    from relia.checks.camera import read_frame

    rgb = scene()
    path = tmp_path / "ref.png"
    path.write_bytes(b"png")
    no_pillow(monkeypatch)
    fake_cv2(monkeypatch, {str(path): np.ascontiguousarray(rgb[..., ::-1])})
    assert np.array_equal(read_frame(str(path)), rgb)  # BGR came back as RGB


def test_an_unreadable_png_with_opencv_alone_is_an_oserror(tmp_path, monkeypatch):
    from relia.checks.camera import read_frame

    no_pillow(monkeypatch)
    fake_cv2(monkeypatch)  # imread gives None, as OpenCV does for a missing or bad file
    with pytest.raises(OSError, match=r"nope\.png"):
        read_frame(str(tmp_path / "nope.png"))


def test_a_png_with_neither_library_names_the_camera_extra(tmp_path, monkeypatch):
    from relia.checks.camera import read_frame

    no_pillow(monkeypatch)
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ValueError, match=r"relia-robotics\[camera\]"):
        read_frame(str(tmp_path / "ref.png"))


def test_guard_reads_png_frames_with_opencv_alone(tmp_path, monkeypatch):
    rgb = scene()
    r, f = tmp_path / "ref.png", tmp_path / "live.png"
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    no_pillow(monkeypatch)
    fake_cv2(monkeypatch, {str(r): bgr, str(f): bgr})
    assert main(["guard", "--ref-image", str(r), "--live-image", str(f)]) == 0


def test_save_ref_writes_ref_png_with_opencv_alone(tmp_path, monkeypatch, capsys):
    import json

    rgb = scene()
    live = tmp_path / "live.npy"
    np.save(live, rgb)
    no_pillow(monkeypatch)
    calls = fake_cv2(monkeypatch)
    out = tmp_path / "setup"
    assert main(["guard", "--save-ref", str(out), "--live-image", str(live), "--json"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert "ref.png" in saved["files"] and (out / "ref.png").exists()
    written = [c for c in calls if c[0] == "imwrite"]
    assert written and np.array_equal(written[0][2], rgb[..., ::-1])  # written as BGR


def test_save_ref_without_an_image_library_still_saves_the_npy(tmp_path, monkeypatch, capsys):
    import json

    live = tmp_path / "live.npy"
    np.save(live, scene())
    no_pillow(monkeypatch)
    monkeypatch.setitem(sys.modules, "cv2", None)
    out = tmp_path / "setup"
    assert main(["guard", "--save-ref", str(out), "--live-image", str(live), "--json"]) == 0
    files = json.loads(capsys.readouterr().out)["files"]
    assert "ref.npy" in files and "ref.png" not in files


@pytest.mark.parametrize("opencv", [True, False])
def test_measure_view_resizes_without_pillow(monkeypatch, capsys, opencv):
    from relia.checks.camera import measure_view

    ref = scene()
    live = ref.repeat(2, axis=0).repeat(2, axis=1)  # the same view at twice the size
    no_pillow(monkeypatch)
    if opencv:
        calls = fake_cv2(monkeypatch)
    else:
        monkeypatch.setitem(sys.modules, "cv2", None)
    _, warnings = measure_view("front", live, ref, [ref] * 4)
    assert not warnings, capsys.readouterr().out
    if opencv:
        assert ("resize", (ref.shape[1], ref.shape[0])) in calls


def test_capture_without_opencv_names_the_camera_extra(tmp_path, monkeypatch, capsys):
    import json

    ref = tmp_path / "ref.npy"
    np.save(ref, scene())
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert main(["guard", "--ref-image", str(ref), "--capture", "0", "--json"]) == 2
    assert "relia-robotics[camera]" in json.loads(capsys.readouterr().out)["error"]

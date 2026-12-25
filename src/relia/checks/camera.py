"""Camera frames for the pre-run checks: read a saved frame, grab a settled one from an
OpenCV camera, and measure a live view against the training view. numpy, OpenCV and Pillow
are imported only inside the functions that need them, so importing this module costs nothing.
Image files go through Pillow when it is installed, else OpenCV: either one is enough."""

from __future__ import annotations

import re
import sys

from relia.core.install import install_hint


def _pillow():
    try:
        from PIL import Image
    except ModuleNotFoundError:
        return None
    return Image


def _opencv():
    try:
        import cv2
    except ModuleNotFoundError:
        return None
    return cv2


def parse_cameras(specs: list[str] | None) -> dict[str, tuple[str, tuple[int, int]]]:
    """--camera NAME=INDEX[:WIDTHxHEIGHT] (default 640x480) -> {name: (index, (w, h))}."""
    out = {}
    for spec in specs or []:
        m = re.fullmatch(r"([^=]+)=([^:]+)(?::(\d+)x(\d+))?", spec.strip(), re.IGNORECASE)
        if not m:
            raise ValueError(
                f"--camera {spec!r}: expected NAME=INDEX[:WIDTHxHEIGHT], e.g. front=0:640x480"
            )
        name, index, w, h = m.groups()
        out[name] = (index, (int(w or 640), int(h or 480)))
    return out


def read_frame(path: str):
    """An image file as an RGB uint8 array: .npy with numpy alone, anything else via Pillow
    or OpenCV."""
    import numpy as np

    if path.lower().endswith(".npy"):
        img = np.load(path, allow_pickle=False)
        if img.ndim == 3 and img.shape[2] == 4:  # RGBA: a camera frame has no alpha
            img = img[..., :3]
    elif (Image := _pillow()) is not None:
        img = np.asarray(Image.open(path).convert("RGB"))
    elif (cv2 := _opencv()) is not None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"OpenCV could not read {path} as an image")
        img = np.ascontiguousarray(bgr[..., ::-1])
    else:
        raise ValueError(
            f"reading {path} needs OpenCV or Pillow ({install_hint('camera')}), "
            "or save the frame as .npy"
        )
    if img.ndim not in (2, 3) or img.size == 0:
        raise ValueError(f"{path} is not an image (shape {img.shape})")
    return img


def write_image(path, img) -> bool:
    """Save an RGB frame as an image file (.png) via Pillow or OpenCV; False if neither is
    installed. A frame OpenCV can't encode raises OSError."""
    import numpy as np

    if (Image := _pillow()) is not None:
        Image.fromarray(img).save(path)
        return True
    if (cv2 := _opencv()) is None:
        return False
    if not cv2.imwrite(str(path), np.ascontiguousarray(img[..., ::-1]) if img.ndim == 3 else img):
        raise OSError(f"OpenCV could not write {path}")
    return True


def resize(img, w: int, h: int):
    """Nearest-neighbour resize with numpy alone (no Pillow or OpenCV needed)."""
    import numpy as np

    rows = (np.arange(h) * img.shape[0] / h).astype(int)
    cols = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[rows][:, cols]


def smooth_resize(img, w: int, h: int):
    """Bilinear resize via Pillow or OpenCV, else the nearest-neighbour numpy one."""
    import numpy as np

    if (Image := _pillow()) is not None:
        return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    if (cv2 := _opencv()) is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return resize(img, w, h)


def grab_frame(source: str, size: tuple[int, int] | None = None, settle_s: float = 1.5):
    """One settled RGB frame from an OpenCV camera (an index like "0", or a device path), at
    `size` (width, height) when given: OpenCV's default is often 640x480 whatever the camera
    was recorded at, and a stretched frame reads as shift and zoom."""
    return grab_stream(source, size, settle_s)[0]


def grab_stream(source: str, size: tuple[int, int] | None = None, settle_s: float = 1.5):
    """grab_frame, plus what the warm-up saw of the stream (settled_stream's stats)."""
    import cv2

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    try:
        if not cap.isOpened():
            hint = (
                " (macOS: allow camera access for the app running this, in System Settings > "
                "Privacy & Security > Camera, then restart it)"
                if sys.platform == "darwin"
                else ""
            )
            raise OSError(f"could not open camera {source}{hint}")
        if size is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        bgr, stats = settled_stream(cap.read, settle_s)
    finally:
        cap.release()
    if bgr is None:
        raise OSError(f"could not read a frame from camera {source}")
    return bgr[..., ::-1], stats


def grab_frame_or_exit(source: str, size: tuple[int, int] | None = None):
    try:
        return grab_frame(source, size)
    except OSError as exc:
        raise SystemExit(f"relia: {exc}") from None


FROZEN_RUN = 5  # this many byte-identical frames in a row: the camera is resending one picture


def settled_frame(read, settle_s: float = 1.5, clock=None):
    """The last good frame once auto-exposure settles (settled_stream), or None."""
    return settled_stream(read, settle_s, clock)[0]


def settled_stream(read, settle_s: float = 1.5, clock=None):
    """Read frames until auto-exposure settles: at least 10 frames and 0.5 s, then until the
    mean brightness of three frames in a row agrees within 2%, or `settle_s` runs out. UVC
    webcams can take over a second to settle, and an early frame reads as a darker scene.
    Returns (the last good frame or None, stats of the same reads, at no extra wait):
    frames_read (good frames), elapsed_s (the whole warm-up), fps (good frames per second from
    the first to the last, None below two), identical_run (most byte-identical frames in a
    row; 1 when no two neighbours match) and all_identical (two or more frames, all one)."""
    import time

    import numpy as np

    clock = clock or time.monotonic
    start, frame, means, n = clock(), None, [], 0
    good, first_t, last_t, run, longest = 0, None, None, 0, 0

    def stats():
        span = (last_t - first_t) if good >= 2 else 0.0
        return {
            "frames_read": good,
            "elapsed_s": round(clock() - start, 3),
            "fps": round((good - 1) / span, 2) if span > 0 else None,
            "identical_run": longest,
            "all_identical": good >= 2 and longest == good,
        }

    while True:
        ok, img = read()
        n += 1
        if ok and img is not None:
            now = clock()
            first_t = now if first_t is None else first_t
            last_t = now
            run = run + 1 if frame is not None and np.array_equal(img, frame) else 1
            longest = max(longest, run)
            good += 1
            frame = img
            means.append(float(img.mean()))
        elapsed = clock() - start
        if elapsed >= settle_s or (n >= 30 and frame is None):
            return frame, stats()
        last = means[-3:]
        if n >= 10 and elapsed >= 0.5 and len(last) == 3:
            if max(last) - min(last) <= 0.02 * max(max(last), 1.0):
                return frame, stats()


def measure_view(cam: str, live, ref, frames):
    """Compare a live frame with the training view; print what moved and the warnings."""
    from relia.checks.preflight import Warning_
    from relia.checks.view_check import MATCH_WEAK, blank, check_view, compare_view

    stretched = []
    if live.shape[:2] != ref.shape[:2]:
        (lh, lw), (h, w) = live.shape[:2], ref.shape[:2]
        if abs((lw / lh) / (w / h) - 1) > 0.05:
            stretched = [Warning_("aspect", (
                f"{cam}: the camera gave {lw}x{lh} and the training frames are {w}x{h}, another "
                "shape: the frame is stretched to fit, so the shift and zoom below are not "
                f"trustworthy. Set the camera to {w}x{h}, as recorded (race-real: "
                f"--camera {cam}=INDEX:{w}x{h}); if it was asked and gave {lw}x{lh}, it may "
                "not support that size."
            ))]  # fmt: skip
            print(stretched[0].line())
        live = smooth_resize(live, w, h)
    v = compare_view(live, ref, frames)
    n = len(frames)
    if blank(v) or (v.match is not None and v.match_floor is not None and v.match < v.match_floor):
        what = "no picture to measure" if blank(v) else "another scene"
        print(f"{cam} vs the first frame of {n} training episodes: {what}.")
        warnings = check_view(v)
        for w_ in warnings:
            print(w_.line())
        return v, stretched + warnings
    print(f"{cam} vs the first frame of {n} training episodes: moved {v.dx:+.1%} of the "
          f"width, {v.dy:+.1%} of the height; tilted {v.degrees:+.1f}°; {v.scale:.0%} of the "
          f"training size; brightness {v.light:.0%} of training.")  # fmt: skip
    if v.match is not None and v.match_floor is not None and v.match_floor < MATCH_WEAK:
        print(f"Scene not checked: the training first frames vary too much to tell another "
              f"scene apart (they match each other at {v.match_floor:.2f}).")  # fmt: skip
    elif v.match is not None:
        print(f"Same scene as training: edge match {v.match:.2f} (another scene scores below "
              f"{v.match_floor:.2f}).")  # fmt: skip
    warnings = check_view(v)
    for w_ in warnings:
        print(w_.line())
    if not warnings and not stretched:
        print("Within 3% shift, 3° tilt, 5% zoom and 20% light of training: no warning.")
    return v, stretched + warnings

"""Before a real-robot session: has the camera or the light moved since the training data?

Compares one live frame (arm at rest) with the training frames on relia's own stress scale:
a camera_shift of severity 1 moves the view 12% of the image width, brightness at severity 1
makes it 60% darker. On relia's simulated SO-101 pick a 6% shift was enough to break the
policy that won clean (docs/findings.md, finding 11), and 6% is hard to see by eye.
numpy only; reading datasets, image files and cameras is the CLI's job."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from relia.checks.preflight import Warning_

SHIFT_PER_SEVERITY = 0.12  # perturb.draw_params: camera_shift dx = 0.12 * severity
DARK_PER_SEVERITY = 0.6  # perturb.draw_params: brightness factor = 1 - 0.6 * severity
DEGREES_PER_SEVERITY = 20.0  # perturb.draw_params: camera_rotate degrees = 20 * severity
ZOOM_PER_SEVERITY = 0.3  # perturb.draw_params: camera_zoom scale = 1 + 0.3 * severity
SHIFT_WARN = 0.03
LIGHT_WARN = 0.2
TILT_WARN = 3.0  # degrees
ZOOM_WARN = 0.05
MATCH_SIZE = (60, 80)  # edges are compared on a small grid: framing noise averages out
MATCH_MARGIN = 0.8  # warn below 0.8x the weakest match among the training frames themselves
MATCH_WEAK = 0.15  # a floor below this can't tell scenes apart: say so instead of "same"
# A live frame darker than this mean, or flatter than this spread (0-255 grey), next to a
# reference with a real picture in it, is a covered lens or a dead stream, not a moved camera.
BLANK_MEAN, BLANK_STD = 10.0, 5.0
# Or darker than a quarter of the reference: past relia's darkest stress (40% of the light), and
# where a covered webcam lands with its gain turned up (a covered lens read 87% darker, PR #28).
BLANK_SHARE = 0.25
PICTURE_MEAN, PICTURE_STD = 20.0, 10.0


@dataclass(frozen=True)
class View:
    dx: float  # live content moved right by this fraction of the width (left if negative)
    dy: float  # down by this fraction of the height (up if negative)
    light: float  # live mean brightness / training mean brightness
    degrees: float = 0.0  # live view turned counter-clockwise by this much (clockwise if < 0)
    scale: float = 1.0  # live view magnified this much (closer if > 1)
    match: float | None = None  # edge correlation with the closest training first frame
    match_floor: float | None = None  # below this the live view is another scene
    frames: int = 0  # training first frames the match was measured against
    live_grey: tuple[float, float] | None = None  # live frame's mean and spread, 0-255 grey
    ref_grey: tuple[float, float] | None = None  # the reference's


def _gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    return img @ np.array([0.299, 0.587, 0.114]) if img.ndim == 3 else img


def reference_frame(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of training frames: one odd episode doesn't move it."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _peak(c: np.ndarray, i: int, axis: int) -> float:
    """Sub-pixel peak position along one axis (parabola through the peak and its neighbours)."""
    n = c.shape[axis]
    idx = np.unravel_index(i, c.shape)
    line = c[:, idx[1]] if axis == 0 else c[idx[0], :]
    p = idx[axis]
    a, b, d = line[(p - 1) % n], line[p], line[(p + 1) % n]
    den = a - 2 * b + d
    off = 0.5 * (a - d) / den if den else 0.0
    pos = p + off
    return pos - n if pos > n / 2 else pos


def _correlate(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Sub-pixel (dy, dx) that moves b onto a, by phase correlation."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = fa * np.conj(fb)
    c = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-9)))
    i = int(np.argmax(c))
    return _peak(c, i, 0), _peak(c, i, 1)


def _log_polar(img: np.ndarray, n_theta: int, n_r: int) -> tuple[np.ndarray, float]:
    """The centred spectrum magnitude on a log-polar grid (angle 0..180°, log radius)."""
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    mag = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win)))
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    cc = np.cos(np.pi * fy) * np.cos(np.pi * fx)
    mag = mag * (1 - cc) * (2 - cc)  # high-pass: the window's own spectrum would anchor it at 0
    cy, cx = h / 2, w / 2
    r_max = min(h, w) / 2 - 1
    log_base = np.log(r_max) / (n_r - 1)
    theta = np.linspace(0, np.pi, n_theta, endpoint=False)[:, None]
    r = np.exp(np.arange(n_r) * log_base)[None, :]
    ys, xs = cy - r * np.sin(theta), cx + r * np.cos(theta)  # image y points down
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 2)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 2)
    fy, fx = ys - y0, xs - x0
    top = mag[y0, x0] * (1 - fx) + mag[y0, x0 + 1] * fx
    bot = mag[y0 + 1, x0] * (1 - fx) + mag[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy, log_base


def _turn_and_scale(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How much a is turned (degrees, counter-clockwise) and magnified relative to b
    (Fourier-Mellin: both show up as a shift of the log-polar spectrum, which ignores where
    the picture sits)."""
    n_theta, n_r = 360, 256
    h, w = a.shape
    k = min(h, w)  # a square centre crop: the spectrum's axes must share one frequency scale
    y, x = (h - k) // 2, (w - k) // 2
    a, b = a[y : y + k, x : x + k], b[y : y + k, x : x + k]
    la, base = _log_polar(a, n_theta, n_r)
    lb, _ = _log_polar(b, n_theta, n_r)
    lo = n_r // 8  # the lowest frequencies hold the window, not the scene
    d_theta, d_r = _correlate(la[:, lo:], lb[:, lo:])
    degrees = d_theta * 180 / n_theta
    return degrees, float(np.exp(-d_r * base))


def _edges(img: np.ndarray) -> np.ndarray:
    """Edge strength on a small grid (area-averaged grey, gradient magnitude, 3x3 blur)."""
    g = _gray(img)
    h, w = g.shape
    gh, gw = min(MATCH_SIZE[0], h), min(MATCH_SIZE[1], w)  # never more cells than pixels
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    sums = np.add.reduceat(np.add.reduceat(g, ys[:-1], axis=0), xs[:-1], axis=1)
    small = sums / np.outer(np.diff(ys), np.diff(xs))
    gy, gx = np.gradient(small)
    m = np.pad(np.hypot(gx, gy), 1, mode="edge")
    return sum(m[i : i + gh, j : j + gw] for i in range(3) for j in range(3))


def _r(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d else 0.0


def scene_match(live: np.ndarray, frames: list[np.ndarray]) -> tuple[float, float] | None:
    """(best, floor): the live frame's edge correlation with its closest training first frame,
    and 0.8x the weakest such match among the training frames themselves (leave one out).
    Another scene (a camera index that moved, another camera) scores below the floor. None
    with fewer than 3 frames: the floor needs a spread to measure. On the first frames of 10
    real SO-101 datasets (wrist, front and overhead cameras), each split in halves: 1/90
    same-scene frames fell below the floor, and 1371/1466 frames from the other scenes did."""
    if len(frames) < 3:
        return None
    fe = [_edges(f) for f in frames]
    best = max(_r(_edges(live), f) for f in fe)
    loo = [max(_r(fe[i], fe[j]) for j in range(len(fe)) if j != i) for i in range(len(fe))]
    return best, MATCH_MARGIN * min(loo)


def compare_view(live: np.ndarray, ref: np.ndarray, frames: list[np.ndarray] | None = None) -> View:
    """How far the live view is from the reference: tilt and zoom from the log-polar spectrum,
    then (with those undone) shift by phase correlation; light by mean brightness. With the
    training first frames, also whether it is the same scene at all (`scene_match`)."""
    from relia.sim.perturb import warp

    a, b = _gray(live), _gray(ref)
    if a.shape != b.shape:
        raise ValueError(f"live frame is {a.shape[::-1]}, training frames are {b.shape[::-1]}")
    h, w = a.shape
    degrees, scale = _turn_and_scale(a, b)
    if abs(degrees) < 0.5 and abs(scale - 1) < 0.01:
        degrees, scale = 0.0, 1.0
    undone = a
    if degrees or scale != 1:
        # undo even a tilt below the warning: phase correlation on a frame turned 2° read a
        # false 13% shift (tested), so the shift is read on the training framing
        undone = warp(a[..., None], np.radians(-degrees), 1 / scale)[..., 0]
    dy, dx = _correlate(undone, b)
    light = float(a.mean() / b.mean()) if b.mean() else 1.0
    m = scene_match(live, frames) if frames is not None else None
    return View(
        dx=dx / w, dy=dy / h, light=light, degrees=degrees, scale=scale,
        match=m[0] if m else None, match_floor=m[1] if m else None,
        frames=len(frames) if frames else 0,
        live_grey=(float(a.mean()), float(a.std())), ref_grey=(float(b.mean()), float(b.std())),
    )  # fmt: skip


def blank_reference(v: View) -> bool:
    """The reference itself has no picture (saved with the lens covered or a black stream):
    nothing can be compared with it."""
    return bool(v.ref_grey) and (v.ref_grey[0] < BLANK_MEAN or v.ref_grey[1] < BLANK_STD)


def blank(v: View) -> bool:
    """No picture to measure: the reference has none, or the live frame has none (covered,
    dark or blank) while the reference has one. Shift, tilt and zoom readings would be noise."""
    if blank_reference(v):
        return True
    if not (v.live_grey and v.ref_grey):
        return False
    (mean, std), (ref_mean, ref_std) = v.live_grey, v.ref_grey
    if mean < BLANK_MEAN or std < BLANK_STD:
        return True  # black or flat: any reference --save-ref accepts has more picture than this
    # Much darker than the reference (a covered lens with the gain turned up): only said when the
    # reference is well lit, so a dim but real scene is still compared, not called covered.
    return mean < BLANK_SHARE * ref_mean and ref_mean >= PICTURE_MEAN and ref_std >= PICTURE_STD


def check_view(v: View) -> list[Warning_]:
    """Warnings for a moved camera or changed light, each with the matching stress severity.
    Another scene altogether gets one warning: its shift and tilt readings would be noise. So
    does a covered, dark or blank frame: there is no picture to read them from."""
    if blank_reference(v):
        ref_mean, ref_std = v.ref_grey  # type: ignore[misc]
        return [Warning_("view", (
            f"the reference frame has no picture (mean brightness {ref_mean:.0f} and spread "
            f"{ref_std:.0f} of 255: saved with the lens covered, or from a camera giving black "
            "frames), so nothing can be compared with it. Save a new reference with the scene "
            "in view, as when recording."
        ))]  # fmt: skip
    if blank(v):
        (mean, std), (ref_mean, ref_std) = v.live_grey, v.ref_grey  # type: ignore[misc]
        return [Warning_("view", (
            f"the camera frame looks covered, dark or blank (mean brightness {mean:.0f} and "
            f"spread {std:.0f} of 255; the reference has {ref_mean:.0f} and {ref_std:.0f}): "
            "check the lens is uncovered and the camera is connected and streaming, then "
            "run this again. No shift, tilt or zoom can be read from it."
        ))]  # fmt: skip
    if v.match is not None and v.match_floor is not None and v.match < v.match_floor:
        light = ""
        if abs(v.light - 1) >= LIGHT_WARN:
            light = (
                f" It is also {abs(v.light - 1):.0%} "
                f"{'darker' if v.light < 1 else 'brighter'} than the training frames."
            )
        return [Warning_("scene", (
            f"the live view looks like none of the {v.frames} training first frames (edge "
            f"match {v.match:.2f}; the training frames match each other at {v.match_floor:.2f} "
            "or more). Check this is the camera the policy was trained with: OpenCV camera "
            "indexes change between sessions (after sleep, or when a phone or another camera "
            "connects). A wrist camera sees what the arm points at, so also pose the arm as "
            "the demos started. If both are right, the scene has changed beyond what relia's "
            f"stress axes cover.{light}"
        ))]  # fmt: skip
    out: list[Warning_] = []
    for frac, dirs, dim in ((v.dx, ("right", "left"), "width"), (v.dy, ("down", "up"), "height")):
        if abs(frac) >= SHIFT_WARN:
            sev = abs(frac) / SHIFT_PER_SEVERITY
            out.append(Warning_("view", (
                f"the camera view has moved {abs(frac):.0%} of the image {dim} "
                f"({dirs[0] if frac > 0 else dirs[1]}) since the training frames, about relia's "
                f"camera_shift at severity {sev:.1f}. On relia's simulated SO-101 pick a 6% shift "
                "broke the policy that won clean; move the camera back, or race your checkpoints "
                f"with --axis camera_shift --severity {sev:.1f} first."
            )))  # fmt: skip
    if abs(v.degrees) >= TILT_WARN:
        sev = abs(v.degrees) / DEGREES_PER_SEVERITY
        way = "counter-clockwise" if v.degrees > 0 else "clockwise"
        size = (
            f"about relia's camera_rotate at severity {sev:.1f}"
            if sev <= 1
            else f"beyond relia's largest tilt ({DEGREES_PER_SEVERITY:.0f}°)"
        )
        race = (
            f"race your checkpoints with --axis camera_rotate --severity {sev:.1f} first"
            if sev <= 1
            else "no relia race covers it"
        )
        out.append(Warning_("view", (
            f"the camera is tilted {abs(v.degrees):.0f}° ({way}) since the training frames, "
            f"{size}. On relia's simulated SO-101 pick a 20° tilt broke all three policies we "
            f"raced, including one trained with ±5° of tilt; level the camera, or {race}."
        )))  # fmt: skip
    if abs(v.scale - 1) >= ZOOM_WARN:
        closer = v.scale > 1
        sev = abs(v.scale - 1) / ZOOM_PER_SEVERITY
        if closer and sev > 1:
            out.append(Warning_("view", (
                f"the camera is about {v.scale - 1:.0%} closer than in the training frames, "
                f"beyond relia's largest zoom ({1 + ZOOM_PER_SEVERITY:.1f}x); move it back."
            )))  # fmt: skip
        elif closer:
            out.append(Warning_("view", (
                f"the camera is about {v.scale - 1:.0%} closer than in the training frames, about "
                f"relia's camera_zoom at severity {sev:.1f}; move it back, or race your "
                f"checkpoints with --axis camera_zoom --severity {sev:.1f} first."
            )))  # fmt: skip
        else:
            out.append(Warning_("view", (
                f"the camera is about {1 - v.scale:.0%} further away than in the training "
                "frames; relia's camera_zoom axis only tests a closer camera, so move it back if "
                "you can."
            )))  # fmt: skip
    change = v.light - 1
    if abs(change) >= LIGHT_WARN:
        if change < 0:
            sev = -change / DARK_PER_SEVERITY
            text = (
                f"the scene is {-change:.0%} darker than the training frames, about relia's "
                f"brightness at severity {sev:.1f}; add light, or race your checkpoints with "
                f"--axis brightness --severity {sev:.1f} first."
            )
        else:
            text = (
                f"the scene is {change:.0%} brighter than the training frames; relia's brightness "
                "axis only tests darker scenes, so match the training light if you can."
            )
        out.append(Warning_("light", text))
    return out

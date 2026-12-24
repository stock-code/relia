"""`--sim-ref`: does the real camera sit where the simulator's camera does?

check-view compares a live frame with a training frame from the same camera, so a change of light
is a finding. A simulator's render of the same scene differs in light, colour and texture by
nature. Here only structure is compared: edge strength, evened out by the edges around it, is
searched over tilt, zoom and shift for the pose where the two pictures line up best. A pair that
never lines up is reported as such and fails: no reading is made up from it. numpy only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from relia.checks.preflight import Warning_
from relia.checks.view_check import (
    BLANK_MEAN,
    BLANK_STD,
    DEGREES_PER_SEVERITY,
    SHIFT_PER_SEVERITY,
    SHIFT_WARN,
    TILT_WARN,
    ZOOM_PER_SEVERITY,
    ZOOM_WARN,
    _gray,
    _r,
)

LABEL = "sim-to-real structural check"
RELAXED = f"{LABEL}: brightness, colour and texture are not compared"
COARSE, FINE = 80, 160  # grid widths: the search, then the reading
# The search. A best fit on its rim is not a reading: the real one may lie outside, or nowhere.
TILTS = np.arange(-24.0, 24.1, 3.0)
ZOOMS = np.geomspace(0.72, 1.4, 12)
REACH = 0.3  # of the width and height
# 65 simulator frames against photo-real repaints of them (3 views) matched at 0.53 or more. Of
# 2,600 pairs made from 113 real benches that share nothing, 8 did better than this limit, and
# none of those lined up within the warning limits.
MATCH_MIN = 0.45
EVEN = 0.5  # how far faint edges are raised to strong ones (0 is fully): in shares of the mean edge
# Several first frames must show one view: the median of each one's correlation with the others'
# mean. Fixed cameras in public simulated datasets gave 0.75 or more; wrist cameras that start
# anywhere, and sets that move the camera or the furniture per episode, mostly less.
AGREE_MIN = 0.75
# Once lined up, each side third and each quarter must match by itself: what is left of a partly
# covered view still lines up. In the 65 views above, plain, dimmed or moved, the weakest part
# scored 0.19 or more; with a third covered it is near 0, and 188 of 195 such views failed. The
# other 7 hid a stretch of table where the render shows next to nothing: that can't be seen.
PART_MIN = 0.15
# Moving the picture past a warning limit must cost at least this share of the match, or the scene
# can't tell the two poses apart (one table edge looks the same all along it).
DISTINCT = 0.03


@dataclass(frozen=True)
class Alignment:
    """The live picture against the render: content right by dx of the width and down by dy of the
    height, turned counter-clockwise by `degrees`, magnified by `scale`; `match` is the edge
    correlation there (1 is the same edges)."""

    dx: float
    dy: float
    degrees: float
    scale: float
    match: float
    distinct: float  # the share of the match lost by the best pose past a warning limit
    rim: bool  # the best fit lies on the edge of the search
    blank: str | None = None  # "live" or "reference": that picture is black or flat
    greys: tuple[float, float] = (0.0, 0.0)  # that picture's mean and spread, 0-255
    weakest: float = 1.0  # the match in the worst third or quarter of the picture
    agree: float = 1.0  # how far several renders show one view; under AGREE_MIN nothing is searched

    @property
    def found(self) -> bool:
        return not (self.blank or self.rim or self.mixed) and self.match >= MATCH_MIN

    @property
    def mixed(self) -> bool:
        return self.agree < AGREE_MIN

    @property
    def clear(self) -> bool:
        return self.distinct >= DISTINCT


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """The mean over (2k+1) x (2k+1) cells."""
    n = 2 * k + 1
    c = np.pad(np.pad(a, k, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / n**2


def structure(img: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Edge strength on a grid of (rows, columns), divided by the mean edge strength around it: a
    faint edge in a dark corner counts like a bright one, whichever side of it is lighter."""
    g = _gray(img)
    (h, w), (gh, gw) = g.shape, grid
    ys, xs = np.linspace(0, h, gh + 1).astype(int), np.linspace(0, w, gw + 1).astype(int)
    sums = np.add.reduceat(np.add.reduceat(g, ys[:-1], axis=0), xs[:-1], axis=1)
    gy, gx = np.gradient(_box(sums / np.outer(np.diff(ys), np.diff(xs)), 1))
    m = np.hypot(gx, gy)
    around = _box(m, max(2, gw // 12)) + EVEN * m.mean() + 1e-9
    return _box(np.minimum(m / around, 3.0), 1)


def _turned(
    a: np.ndarray, degrees: float, scale: float, dy: float = 0.0, dx: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """a turned counter-clockwise and magnified about its centre, then moved by (dy, dx) cells,
    and where it has cells."""
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = (xx - (w - 1) / 2 - dx) / scale, (yy - (h - 1) / 2 - dy) / scale
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    sx, sy = (w - 1) / 2 + c * u - s * v, (h - 1) / 2 + s * u + c * v
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    x0 = np.clip(np.floor(sx).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(sy).astype(int), 0, h - 2)
    fx, fy = sx - x0, sy - y0
    top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
    bot = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
    return np.where(inside, top * (1 - fy) + bot * fy, 0.0), inside.astype(np.float64)


class _Matcher:
    """Correlation of the live map with a moved reference map at every shift within REACH, each
    over the cells both pictures cover (masked normalized correlation, by FFT)."""

    def __init__(self, live: np.ndarray) -> None:
        self.map = live
        h, w = self.shape = live.shape
        self.pad = (2 * h, 2 * w)
        live = live - live.mean()
        self.live, self.live2 = self._fft(live), self._fft(live * live)
        self.ones = self._fft(np.ones_like(live))
        ry, rx = int(REACH * h), int(REACH * w)
        self.dy, self.dx = np.arange(-ry, ry + 1), np.arange(-rx, rx + 1)

    def _fft(self, a: np.ndarray) -> np.ndarray:
        return np.fft.rfft2(a, self.pad)

    def surface(self, ref: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Correlation at each (dy, dx); -1 where under 40% of the live picture is covered."""

        def at(f: np.ndarray) -> np.ndarray:
            return np.fft.irfft2(f, self.pad)[np.ix_(self.dy, self.dx)]

        ref = (ref - ref.sum() / cells.sum()) * cells
        r, r2 = np.conj(self._fft(ref)), np.conj(self._fft(ref * ref))
        m = np.conj(self._fft(cells))
        n = np.maximum(at(self.ones * m), 1.0)
        a, b = at(self.live * m), at(self.ones * r)
        var = np.maximum(at(self.live2 * m) - a * a / n, 1e-9) * np.maximum(
            at(self.ones * r2) - b * b / n, 1e-9
        )
        c = (at(self.live * r) - a * b / n) / np.sqrt(var)
        return np.where(n > 0.4 * self.shape[0] * self.shape[1], c, -1.0)

    def best(self, ref: np.ndarray, degrees: float, scale: float) -> tuple[float, float, float]:
        """(match, dy, dx) at this tilt and zoom, the shift in shares of the picture, sub-cell."""
        c = self.surface(*_turned(ref, degrees, scale))
        i, j = np.unravel_index(int(np.argmax(c)), c.shape)

        def off(line: np.ndarray, p: int) -> float:
            if p in (0, len(line) - 1):
                return 0.0
            lo, mid, hi = line[p - 1 : p + 2]
            bend = lo - 2 * mid + hi
            return 0.5 * (lo - hi) / bend if bend < 0 else 0.0

        return (
            float(c[i, j]),
            float(self.dy[i] + off(c[:, j], i)) / self.shape[0],
            float(self.dx[j] + off(c[i], j)) / self.shape[1],
        )


def _distinct(m: _Matcher, ref: np.ndarray, fit: tuple) -> float:
    """The share of the match lost by the best pose that is past one warning limit."""
    match, degrees, scale, dy, dx = fit
    c = m.surface(*_turned(ref, degrees, scale))
    far = (np.abs(m.dy / m.shape[0] - dy)[:, None] >= SHIFT_WARN) | (
        np.abs(m.dx / m.shape[1] - dx)[None, :] >= SHIFT_WARN
    )
    rivals = [float(c[far].max())]
    rivals += [m.best(ref, degrees + d, scale)[0] for d in (-TILT_WARN, TILT_WARN)]
    rivals += [m.best(ref, degrees, scale * z)[0] for z in (1 - ZOOM_WARN, 1 + ZOOM_WARN)]
    return 1 - max(rivals) / match if match > 0 else 0.0


def _weakest(live: np.ndarray, ref: np.ndarray, fit: tuple) -> float:
    """The lowest match of any side third or quarter of the picture, with the render laid over it;
    parts where the render shows little are left out, as nothing could be missed there."""
    _, degrees, scale, dy, dx = fit
    h, w = live.shape
    ref, cells = _turned(ref, degrees, scale, dy * h, dx * w)
    y, x, spread = h // 3, w // 3, ref[cells > 0].std()
    parts = [np.s_[:, :x], np.s_[:, w - x :], np.s_[:y], np.s_[h - y :]]
    parts += [np.s_[a, b] for a in (np.s_[: h // 2], np.s_[h // 2 :])
              for b in (np.s_[: w // 2], np.s_[w // 2 :])]  # fmt: skip
    found = [1.0]
    for part in parts:
        both = cells[part] > 0
        if both.mean() > 0.5 and ref[part][both].std() > 0.6 * spread:
            found.append(_r(live[part][both], ref[part][both]))
    return min(found)


def agreement(maps: list[np.ndarray]) -> float:
    """The median correlation of each map with the mean of the others; 1 for a single one."""
    if len(maps) < 2:
        return 1.0
    total = np.sum(maps, axis=0)
    return float(np.median([_r(x, (total - x) / (len(maps) - 1)) for x in maps]))


def align(live: np.ndarray, refs: list[np.ndarray]) -> Alignment:
    """Where the live picture lies against the simulator's renders (one, or the first frames of
    several episodes, whose edges are averaged: what stays put adds up, what moves fades). The two
    may differ in size: both are read on one grid."""

    def empty(img: np.ndarray) -> bool:
        g = _gray(img)
        return bool(g.mean() < BLANK_MEAN or g.std() < BLANK_STD)

    shown = [r for r in refs if not empty(r)]  # some episodes open on a frame not yet rendered
    if not shown or empty(live):
        name, g = ("live", _gray(live)) if shown else ("reference", _gray(refs[0]))
        greys = (float(g.mean()), float(g.std()))
        return Alignment(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, False, name, greys)
    refs = shown

    (h, w), (lh, lw) = refs[0].shape[:2], live.shape[:2]

    def maps(width: int) -> tuple[_Matcher, list[np.ndarray]]:
        cols = min(width, w, lw)
        grid = max(1, min(round(h * cols / w), h, lh)), cols
        return _Matcher(structure(live, grid)), [structure(r, grid) for r in refs]

    m, each = maps(COARSE)
    agree = agreement(each)
    if agree < AGREE_MIN:
        return Alignment(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, False, agree=agree)
    ref = np.mean(each, axis=0)
    starts = sorted(((m.best(ref, d, z)[0], d, z) for d in TILTS for z in ZOOMS), reverse=True)
    m, each = maps(FINE)
    ref = np.mean(each, axis=0)
    fits = []
    for _, d, z in starts[:3]:
        step_d, step_z = 1.5, 0.03
        for _ in range(4):
            fit = max(
                (*((p := m.best(ref, d + i * step_d, z * (1 + j * step_z)))[:1]),
                 d + i * step_d, z * (1 + j * step_z), p[1], p[2])
                for i in (-1, 0, 1) for j in (-1, 0, 1)
            )  # fmt: skip
            _, d, z, _, _ = fit
            step_d, step_z = step_d / 2, step_z / 2
        fits.append(fit)
    fit = max(fits)
    match, degrees, scale, dy, dx = fit
    rim = (abs(degrees) >= TILTS[-1] or not ZOOMS[0] < scale < ZOOMS[-1]
           or max(abs(dx), abs(dy)) >= REACH - 0.02)  # fmt: skip
    return Alignment(dx, dy, degrees, scale, match, _distinct(m, ref, fit), bool(rim),
                     weakest=_weakest(m.map, ref, fit), agree=agree)  # fmt: skip


def check_alignment(a: Alignment) -> list[Warning_]:
    """One warning when the pictures can't be lined up, else one per limit passed."""
    mean, std = a.greys
    if a.blank == "reference":
        return [Warning_("view", (
            f"the simulator's picture has nothing in it (mean brightness {mean:.0f} and spread "
            f"{std:.0f} of 255), so nothing can be compared with it. Render it again with the "
            "scene in view."
        ))]  # fmt: skip
    if a.blank:
        return [Warning_("view", (
            f"the camera frame looks covered, dark or blank (mean brightness {mean:.0f} and "
            f"spread {std:.0f} of 255): check the lens is uncovered and the camera is connected "
            "and streaming, then run this again. No shift, tilt or zoom can be read from it."
        ))]  # fmt: skip
    if a.mixed:
        return [Warning_("scene", (
            f"the simulated episodes don't start from one view (their first frames agree at "
            f"{a.agree:.2f}; a fixed camera gives {AGREE_MIN:.2f} or more): the camera or the "
            "scene moves between episodes, or this is a wrist camera. Render one picture as the "
            "bench is set up now, and compare with that: relia guard --ref-image render.png "
            "--sim-ref --capture INDEX."
        ))]  # fmt: skip
    if a.match >= MATCH_MIN and not a.clear:  # first: such a fit can land anywhere
        return [Warning_("scene", (
            "the scene is too plain to tell where the camera is: the pictures line up about as "
            f"well with the camera moved past a limit ({SHIFT_WARN:.0%} shift, {TILT_WARN:.0f}° "
            f"tilt, {ZOOM_WARN:.0%} zoom). Bring something with corners into both views, such as "
            "the arm, a mat or a box."
        ))]  # fmt: skip
    if not a.found:
        why = (
            "the best fit is at the edge of what is searched, "
            f"{REACH:.0%} shift, {TILTS[-1]:.0f}° tilt, {ZOOMS[0]:.2f}x to {ZOOMS[-1]:.1f}x zoom"
            if a.rim
            else f"edge match {a.match:.2f}, under {MATCH_MIN:.2f}"
        )
        return [Warning_("scene", (
            f"the live view can't be lined up with the simulator's picture ({why}), so no shift, "
            "tilt or zoom is given. Check that this is the right camera, that the arm is posed as "
            "in the render (a wrist camera sees what the arm points at), and that the simulated "
            "scene has the bench's mat, fixtures and objects where they really are."
        ))]  # fmt: skip
    if a.weakest < PART_MIN:
        return [Warning_("view", (
            "the camera looks partly covered: most of the picture lines up with the render, but "
            f"one side or corner shows something else (edge match {a.weakest:.2f} there). Check "
            "the lens for tape, a cable or a finger, and that the part of the bench seen there is "
            "as in the render."
        ))]  # fmt: skip
    fix = "Move the camera, or move the simulator's to match and render again"
    out = []
    for frac, dirs, dim in ((a.dx, ("right", "left"), "width"), (a.dy, ("low", "high"), "height")):
        if abs(frac) >= SHIFT_WARN:
            out.append(Warning_("view", (
                f"the real picture sits {abs(frac):.0%} of the image {dim} too far "
                f"{dirs[0] if frac > 0 else dirs[1]} of the simulator's, about relia's "
                f"camera_shift at severity {abs(frac) / SHIFT_PER_SEVERITY:.1f}. {fix}."
            )))  # fmt: skip
    if abs(a.degrees) >= TILT_WARN:
        way = "counter-clockwise" if a.degrees > 0 else "clockwise"
        out.append(Warning_("view", (
            f"the real picture is turned {abs(a.degrees):.0f}° {way} from the simulator's, about "
            f"relia's camera_rotate at severity {abs(a.degrees) / DEGREES_PER_SEVERITY:.1f}. "
            f"{fix}."
        )))  # fmt: skip
    if abs(a.scale - 1) >= ZOOM_WARN:
        way = "larger" if a.scale > 1 else "smaller"
        size = f", about relia's camera_zoom at severity {(a.scale - 1) / ZOOM_PER_SEVERITY:.1f}"
        out.append(Warning_("view", (
            f"things look {abs(a.scale - 1):.0%} {way} than in the simulator"
            f"{size if a.scale > 1 else ''}: the camera is too "
            f"{'close' if a.scale > 1 else 'far away'}, or its field of view differs from the "
            f"simulator's. {fix}."
        )))  # fmt: skip
    return out


def compare_with_sim(live: np.ndarray, refs: list[np.ndarray]) -> tuple[bool, list[str]]:
    """(lined up within the limits, the lines to print): the label first, so that nobody reads a
    pass as "the light and colours match too"."""
    (lh, lw), (h, w) = live.shape[:2], refs[0].shape[:2]
    if abs((lw / lh) / (w / h) - 1) > 0.05:
        return False, [RELAXED, Warning_("aspect", (
            f"the camera gives {lw}x{lh} and the render is {w}x{h}, another shape, so the two "
            f"can't be laid over each other. Render at the camera's shape, or set the camera to "
            f"{w}x{h}."
        )).line()]  # fmt: skip
    a = align(live, refs)
    warnings = check_alignment(a)
    lines = [RELAXED]
    if a.found and a.clear:
        lines.append(f"view: moved {a.dx:+.1%} of the width, {a.dy:+.1%} of the height; tilted "
                     f"{a.degrees:+.1f}°; {a.scale:.0%} of the simulated size; edge match "
                     f"{a.match:.2f}")  # fmt: skip
    if not warnings:
        lines.append(f"Within {SHIFT_WARN:.0%} shift, {TILT_WARN:.0f}° tilt and {ZOOM_WARN:.0%} "
                     "zoom of the simulator's camera.")  # fmt: skip
    return not warnings, [*lines, *(x.line() for x in warnings)]

"""Tester: a tilted camera (camera_rotate) and a closer camera (camera_zoom) move the image the
way a remounted camera would, on relia's seeded severity scale."""

import numpy as np

from relia.core.axes import AXES
from relia.sim.perturb import draw_params, perturb_image


def marker(h=96, w=128, dx=20, dy=0):
    """A black image with one bright 3x3 dot at (centre + dx, centre + dy)."""
    img = np.zeros((h, w, 3), np.uint8)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    y, x = round(cy + dy), round(cx + dx)
    img[y - 1 : y + 2, x - 1 : x + 2] = 255
    return img


def where(img):
    """Centre of the bright pixels, relative to the image centre (x right, y down)."""
    g = img.astype(float).sum(axis=2)
    ys, xs = np.nonzero(g > g.max() / 2)
    h, w = g.shape
    return xs.mean() - (w - 1) / 2, ys.mean() - (h - 1) / 2


def test_both_are_camera_axes():
    assert AXES["camera_rotate"].kind == "camera" and AXES["camera_zoom"].kind == "camera"


def test_rotation_turns_the_view_about_its_centre_counter_clockwise():
    x, y = where(perturb_image(marker(dx=20), "camera_rotate", {"degrees": 90}, None))
    assert abs(x) < 1 and abs(y + 20) < 1  # right of centre -> above centre
    x, y = where(perturb_image(marker(dx=20), "camera_rotate", {"degrees": 10}, None))
    assert abs(x - 20 * np.cos(np.radians(10))) < 1 and abs(y + 20 * np.sin(np.radians(10))) < 1


def test_rotation_leaves_black_corners_like_camera_shift_leaves_a_black_edge():
    img = np.full((96, 128, 3), 200, np.uint8)
    out = perturb_image(img, "camera_rotate", {"degrees": 20}, None)
    assert out[0, 0].max() == 0 and out[48, 64].min() == 200


def test_zoom_moves_things_away_from_the_centre_and_keeps_the_frame_full():
    x, y = where(perturb_image(marker(dx=20, dy=10), "camera_zoom", {"scale": 1.25}, None))
    assert abs(x - 25) < 1 and abs(y - 12.5) < 1
    img = np.full((96, 128, 3), 200, np.uint8)
    assert perturb_image(img, "camera_zoom", {"scale": 1.3}, None).min() == 200


def test_severity_zero_leaves_the_image_exactly_as_it_was():
    img = np.random.default_rng(0).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    rng = np.random.default_rng(1)
    for axis in ("camera_rotate", "camera_zoom"):
        params = draw_params(axis, 0.0, rng, 30, 1.0)
        assert np.array_equal(perturb_image(img, axis, params, None), img), axis


def test_severity_scale_is_20_degrees_either_way_and_30_percent_closer():
    rots = {draw_params("camera_rotate", 1.0, np.random.default_rng(s), 30, 1.0)["degrees"]
            for s in range(20)}  # fmt: skip
    assert rots == {20.0, -20.0}
    assert draw_params("camera_rotate", 0.5, np.random.default_rng(0), 30, 1.0)["degrees"] in (
        10.0,
        -10.0,
    )
    assert draw_params("camera_zoom", 1.0, np.random.default_rng(0), 30, 1.0) == {"scale": 1.3}
    assert draw_params("camera_zoom", 0.5, np.random.default_rng(0), 30, 1.0) == {"scale": 1.15}

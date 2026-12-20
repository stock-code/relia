"""Tester: check-view reads a moved camera or changed light back on relia's own stress scale."""

import numpy as np

from relia.checks.view_check import _gray, check_view, compare_view, reference_frame
from relia.sim.perturb import perturb_image


def scene(seed=0, h=96, w=128):
    """A textured scene: smooth blobs plus edges, like a table with objects."""
    rng = np.random.default_rng(seed)
    base = rng.random((h // 8, w // 8, 3))
    img = np.kron(base, np.ones((8, 8, 1))) * 160 + 40
    img[30:50, 40:70] = [200, 60, 60]  # a box
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_the_same_view_reads_as_unmoved_and_gives_no_warning():
    ref = scene()
    v = compare_view(ref, ref)
    assert abs(v.dx) < 0.005 and abs(v.dy) < 0.005 and abs(v.light - 1) < 0.01
    assert check_view(v) == []


def test_relias_camera_shift_reads_back_as_its_own_size_both_ways():
    ref = scene()
    for dx in (0.06, -0.06, 0.12, -0.12):
        moved = perturb_image(ref, "camera_shift", {"dx": dx}, None)
        assert abs(compare_view(moved, ref).dx - dx) < 0.005, dx


def test_a_vertical_move_is_measured_too():
    ref = scene()
    moved = np.roll(ref, 6, axis=0)  # 6 of 96 rows down
    assert abs(compare_view(moved, ref).dy - 6 / 96) < 0.005


def test_darker_light_reads_as_its_factor():
    ref = scene()
    dark = perturb_image(ref, "brightness", {"factor": 0.7}, None)
    v = compare_view(dark, ref)
    assert abs(v.light - 0.7) < 0.02 and abs(v.dx) < 0.005


def test_sensor_noise_does_not_fake_a_move():
    ref = scene()
    noisy = perturb_image(ref, "noise", {"sigma": 20}, np.random.default_rng(1))
    v = compare_view(noisy, ref)
    assert abs(v.dx) < 0.005 and abs(v.dy) < 0.005


def test_past_the_limits_it_warns_with_the_matching_stress_severity():
    ref = scene()
    moved = perturb_image(ref, "camera_shift", {"dx": 0.06}, None)
    w = check_view(compare_view(moved, ref))
    assert len(w) == 1 and "6%" in w[0].text and "camera_shift" in w[0].text
    assert "severity 0.5" in w[0].text
    dark = perturb_image(ref, "brightness", {"factor": 0.7}, None)
    w = check_view(compare_view(dark, ref))
    assert len(w) == 1 and "30% darker" in w[0].text and "brightness" in w[0].text


def test_small_differences_stay_quiet():
    ref = scene()
    moved = perturb_image(ref, "camera_shift", {"dx": 0.02}, None)
    assert check_view(compare_view(moved, ref)) == []
    dim = perturb_image(ref, "brightness", {"factor": 0.9}, None)
    assert check_view(compare_view(dim, ref)) == []


def test_the_reference_is_the_median_so_one_odd_episode_does_not_move_it():
    frames = [scene() for _ in range(4)] + [np.zeros_like(scene())]
    ref = reference_frame(frames)
    assert np.array_equal(ref, scene())


def smooth_scene(seed=0, h=240, w=320):
    """A camera-sized scene of soft shapes (like a rendered table top), not an 8-px block grid,
    whose axis-aligned edges dominate the spectrum in a way real frames don't."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w), 90.0)
    for _ in range(25):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r, v = rng.uniform(6, 30), rng.uniform(-60, 90)
        img += v * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r**2))
    img[100:150, 140:180] = 210  # a box
    return np.clip(np.repeat(img[..., None], 3, axis=2), 0, 255).astype(np.uint8)


def test_a_tilted_camera_reads_back_as_its_angle_both_ways():
    # Found on so101-sim: a 20° tilt broke all three policies (finding 13), and check-view
    # measured only shift and light, so it would have passed a tilted camera.
    ref = smooth_scene()
    for deg in (5, -5, 10, -10, 20):
        tilted = perturb_image(ref, "camera_rotate", {"degrees": deg}, None)
        v = compare_view(tilted, ref)
        assert abs(v.degrees - deg) < 1.0, (deg, v)


def test_a_closer_camera_reads_back_as_its_magnification():
    ref = smooth_scene()
    for scale in (1.1, 1.15, 1.3):
        closer = perturb_image(ref, "camera_zoom", {"scale": scale}, None)
        assert abs(compare_view(closer, ref).scale - scale) < 0.03, scale


def test_shift_is_still_measured_and_an_unmoved_view_reads_as_untilted():
    ref = smooth_scene()
    v = compare_view(ref, ref)
    assert abs(v.degrees) < 0.5 and abs(v.scale - 1) < 0.01
    moved = perturb_image(ref, "camera_shift", {"dx": 0.06}, None)
    v = compare_view(moved, ref)
    assert abs(v.dx - 0.06) < 0.005 and abs(v.degrees) < 1.0 and abs(v.scale - 1) < 0.03


def test_tilt_and_zoom_warn_with_the_matching_stress_severity():
    ref = smooth_scene()
    w = check_view(compare_view(perturb_image(ref, "camera_rotate", {"degrees": 10}, None), ref))
    assert len(w) == 1 and "tilted 10" in w[0].text and "camera_rotate --severity 0.5" in w[0].text
    w = check_view(compare_view(perturb_image(ref, "camera_zoom", {"scale": 1.15}, None), ref))
    assert len(w) == 1 and "% closer" in w[0].text and "camera_zoom --severity 0.5" in w[0].text
    w = check_view(compare_view(perturb_image(ref, "camera_rotate", {"degrees": 2}, None), ref))
    assert w == []


def test_a_camera_further_away_reads_back_and_says_relia_only_tests_closer():
    from relia.sim.perturb import warp

    ref = smooth_scene()
    far = warp(ref.astype(np.float32), 0.0, 0.85).astype(np.uint8)
    v = compare_view(far, ref)
    assert abs(v.scale - 0.85) < 0.03
    w = check_view(v)  # the black border it adds also reads as darker, which is true
    assert any("further away" in x.text for x in w)


def test_tilt_and_zoom_past_relias_largest_say_so_instead_of_severity_one():
    from relia.checks.view_check import View

    w = check_view(View(0.0, 0.0, 1.0, degrees=35.0))
    assert len(w) == 1 and "beyond relia's largest tilt (20°)" in w[0].text
    w = check_view(View(0.0, 0.0, 1.0, scale=1.5))
    assert len(w) == 1 and "beyond relia's largest zoom (1.3x)" in w[0].text


def test_a_small_tilt_is_undone_before_the_shift_is_read():
    # Reading the shift on a frame turned 2° (below the tilt warning) without undoing the turn
    # gave a false 13% shift; the turn is undone first, so a 2° tilt gives no warning at all.
    ref = smooth_scene()
    v = compare_view(perturb_image(ref, "camera_rotate", {"degrees": 2}, None), ref)
    assert abs(v.dx) < 0.01 and abs(v.dy) < 0.01 and check_view(v) == []


def demos_first_frames(n=8):
    """First frames of n demos in one scene: the box placed a little differently each time and
    the camera settled within a pixel or two."""
    out = []
    for i in range(n):
        img = scene(seed=0).astype(float)
        img[30:50, 40:70] = scene(seed=0)[10:30, 10:40]  # the box's spot shows the table
        y, x = 26 + (i % 3) * 4, 36 + (i % 4) * 5
        img[y : y + 20, x : x + 30] = [200, 60, 60]
        img = np.roll(img, (i % 2, (i % 3) - 1), axis=(0, 1))
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def test_a_different_scene_says_check_the_camera_and_nothing_else():
    # A camera index that moved (after sleep, a new device) shows another scene. Its shift
    # and tilt readings are noise, so the only warning is: is this the training camera?
    frames = demos_first_frames()
    other = scene(seed=7)
    v = compare_view(other, reference_frame(frames), frames)
    warnings = check_view(v)
    assert v.match is not None and v.match < v.match_floor
    assert [w.issue for w in warnings] == ["scene"]
    assert "camera" in warnings[0].line() and "index" in warnings[0].line()
    assert "pose" in warnings[0].line()  # a wrist camera sees what the arm points at


def test_another_scene_that_is_also_darker_keeps_the_light_reading():
    frames = demos_first_frames()
    dark = (scene(seed=7) * 0.4).astype(np.uint8)
    w = check_view(compare_view(dark, reference_frame(frames), frames))
    assert [x.issue for x in w] == ["scene"] and "darker" in w[0].line()


def test_the_training_scene_with_the_box_moved_still_matches():
    frames = demos_first_frames()
    live = demos_first_frames(9)[-1]  # a ninth demo's start: same scene, box elsewhere
    v = compare_view(live, reference_frame(frames), frames)
    assert v.match >= v.match_floor
    assert all(w.issue != "scene" for w in check_view(v))


def test_too_few_training_frames_skip_the_scene_check():
    frames = demos_first_frames(2)
    v = compare_view(scene(seed=7), reference_frame(frames), frames)
    assert v.match is None and all(w.issue != "scene" for w in check_view(v))


def test_a_covered_or_blank_camera_says_so_and_nothing_else():
    """A covered lens or a dead stream (lerobot #5712) used to print shift, tilt and zoom read
    from noise next to "87% darker"; now it is one plain warning."""
    ref = scene()
    rng = np.random.default_rng(1)
    for live in (
        np.clip(rng.normal(2, 1, ref.shape), 0, 255).astype(np.uint8),  # a covered lens
        np.zeros_like(ref),  # a black stream
        np.full_like(ref, 128),  # a flat grey frame: no picture at all
        perturb_image(ref, "brightness", {"factor": 0.13}, None),  # covered, gain up (PR #28)
    ):
        warnings = check_view(compare_view(live, ref))
        assert len(warnings) == 1, [w.line() for w in warnings]
        text = warnings[0].line()
        assert "covered, dark or blank" in text and "camera_shift" not in text


def test_a_dim_but_real_picture_is_not_called_covered():
    ref = scene()
    dim = perturb_image(ref, "brightness", {"factor": 0.4}, None)
    lines = [w.line() for w in check_view(compare_view(dim, ref))]
    assert lines and not any("covered" in x for x in lines)
    flat_ref = np.full_like(ref, 3)  # a reference that is itself dark: only that is said
    lines = [w.line() for w in check_view(compare_view(flat_ref, flat_ref))]
    assert len(lines) == 1 and "reference frame has no picture" in lines[0]


def test_a_black_reference_says_so_instead_of_reading_noise():
    """Seen on a real webcam: a black reference and a black live frame read as "23% darker", and
    the next try as "moved 12%" and "106% brighter". Two frames with no picture compare nothing."""
    rng = np.random.default_rng(2)
    black = np.clip(rng.normal(2, 1, (96, 128, 3)), 0, 255).astype(np.uint8)
    for live in (np.clip(rng.normal(4, 1, black.shape), 0, 255).astype(np.uint8), scene()):
        warnings = check_view(compare_view(live, black))
        assert len(warnings) == 1, [w.line() for w in warnings]
        assert "reference" in warnings[0].line() and "no picture" in warnings[0].line()


def test_a_black_frame_against_a_low_contrast_reference_is_still_called_covered():
    """Found checking 0.1.5: --save-ref accepts a reference with spread 5 or more, but a black
    live frame was only called covered when the reference's spread was 10 or more. Against a
    low-contrast scene (spread 8) it read as "moved 37%" and "98% darker" instead."""
    ref = (scene().astype(float) * 0.25 + 96).astype(np.uint8)  # a real but flat-lit scene
    grey = _gray(ref)
    assert 5 <= grey.std() < 10 and grey.mean() > 20  # saved by --save-ref, yet below the old bar
    black = np.full_like(ref, 2)
    warnings = check_view(compare_view(black, ref))
    assert len(warnings) == 1, [w.line() for w in warnings]
    assert "covered, dark or blank" in warnings[0].line()
    # and the same flat-lit scene, unchanged, is still compared normally
    assert not any("covered" in w.line() for w in check_view(compare_view(ref, ref)))

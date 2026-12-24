"""--sim-ref: a real camera against a simulator's render. Light, colour and texture differ by
nature, so only where things are counts; and a pair that can't be lined up fails, never passes."""

import json
import sys

import numpy as np
import pytest

from relia.checks.sim_view import LABEL, align, compare_with_sim
from relia.checks.view_check import check_view, compare_view
from relia.cli import main


def bench(seed=0, h=330, w=440):
    """What is where: a table edge, a mat and boxes, as one number per surface."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    where = np.where(yy + 0.1 * xx > rng.uniform(80, 110), 1, 0)
    for k in range(2, 11):
        cy, cx, a = rng.uniform(70, h - 60), rng.uniform(50, w - 50), rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        v = (yy - cy) * np.cos(a) - (xx - cx) * np.sin(a)
        where[(np.abs(u) < rng.uniform(12, 45)) & (np.abs(v) < rng.uniform(10, 30))] = k
    return where


def paint(rng, low, high):
    """A colour per surface, all of different brightness, so that every edge can be seen."""
    grey = rng.permutation(np.linspace(low, high, 12))
    return np.clip(grey[:, None] + rng.uniform(-20, 20, (12, 3)), 0, 255)


def render(where, seed=0):
    """The simulator's look: flat, bright colours."""
    return paint(np.random.default_rng(100 + seed), 90, 250)[where].astype(np.uint8)


def photo(where, seed=0, light=0.5):
    """The room's look: other colours, light falling off across the table, texture and noise."""
    rng = np.random.default_rng(200 + seed)
    img = paint(rng, 30, 250)[where]
    h, w = where.shape
    img *= light * np.linspace(0.6, 1.3, w)[None, :, None]
    img += np.kron(rng.normal(0, 5, (h // 6 + 1, w // 6 + 1)), np.ones((6, 6)))[:h, :w, None]
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def seen(img, dx=0.0, dy=0.0, degrees=0.0, scale=1.0, size=(240, 320)):
    """The middle of img, after the picture moved right by dx and down by dy, turned
    counter-clockwise and grew: a real move, with real content at the borders."""
    (rows, cols), (h, w) = img.shape[:2], size
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    u, v = (xx - w / 2 - dx * w) / scale, (yy - h / 2 - dy * h) / scale
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    y = np.clip((rows / 2 + s * u + c * v).round().astype(int), 0, rows - 1)
    x = np.clip((cols / 2 + c * u - s * v).round().astype(int), 0, cols - 1)
    return img[y, x]


@pytest.mark.parametrize("seed", range(4))
def test_another_look_with_the_same_geometry_passes_where_the_default_check_blames_light(seed):
    ref, live = seen(render(bench(seed))), seen(photo(bench(seed), seed, light=0.35))
    said = " ".join(w.text for w in check_view(compare_view(live, ref)))
    assert "darker" in said or "covered, dark" in said, said
    ok, lines = compare_with_sim(live, [ref])
    assert ok, lines
    assert lines[0].startswith(LABEL) and "brightness, colour and texture are not" in lines[0]


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize(
    "move,says",
    [
        ({"dx": 0.06}, "6% of the image width too far right"),
        ({"dx": -0.06}, "6% of the image width too far left"),
        ({"dy": 0.08}, "8% of the image height too far low"),
        ({"degrees": 8}, "turned 8° counter-clockwise"),
        ({"degrees": -8}, "turned 8° clockwise"),
        ({"scale": 1.15}, "larger than in the simulator"),
        ({"scale": 0.88}, "smaller than in the simulator"),
    ],
)
def test_a_moved_camera_is_caught_and_read_back_across_the_change_of_look(seed, move, says):
    ref, live = seen(render(bench(seed))), seen(photo(bench(seed), seed), **move)
    a = align(live, [ref])
    want = {"dx": 0.0, "dy": 0.0, "degrees": 0.0, "scale": 1.0, **move}
    assert a.found and a.clear
    assert abs(a.dx - want["dx"]) < 0.012 and abs(a.dy - want["dy"]) < 0.012
    assert abs(a.degrees - want["degrees"]) < 1 and abs(a.scale - want["scale"]) < 0.025
    ok, lines = compare_with_sim(live, [ref])
    assert not ok and says in " ".join(lines), lines


def test_a_dark_thing_on_light_matches_the_same_thing_light_on_dark():
    ref = seen(render(bench()))
    assert compare_with_sim(255 - ref, [ref])[0]


def test_another_scene_is_not_lined_up_and_no_reading_is_made_up():
    ref = seen(render(bench(0)))
    for other in range(5, 13):
        ok, lines = compare_with_sim(seen(photo(bench(other), other)), [ref])
        text = " ".join(lines)
        assert not ok and "can't be lined up" in text and "moved" not in text, (other, lines)


def test_a_covered_blank_or_noisy_camera_fails_hard():
    ref, rng = seen(render(bench())), np.random.default_rng(3)
    black = np.zeros_like(ref)
    flat = np.full_like(ref, 128)
    for live in (black, flat):
        ok, lines = compare_with_sim(live, [ref])
        assert not ok and "covered, dark or blank" in lines[1], lines
    gain = np.clip(rng.normal(25, 12, ref.shape), 0, 255).astype(np.uint8)  # lens cap, gain up
    ok, lines = compare_with_sim(gain, [ref])
    assert not ok, lines
    ok, lines = compare_with_sim(ref, [black])
    assert not ok and "the simulator's picture has nothing in it" in lines[1]


@pytest.mark.parametrize("seed", [0, 1, 3])  # benches with something to see in every part
def test_a_partly_covered_camera_fails(seed):
    # what is left still lines up, and brightness, which the default check goes by, is not compared
    ref = seen(render(bench(seed)))
    for part in (np.s_[:, :110], np.s_[160:, :], np.s_[:, 210:]):
        live = seen(photo(bench(seed), seed))
        live[part] = np.random.default_rng(1).normal(14, 3, live[part].shape).clip(0, 255)
        ok, lines = compare_with_sim(live, [ref])
        assert not ok, (part, lines)
        text = " ".join(lines)
        assert "partly covered" in text or "can't be lined up" in text, lines


def test_a_black_first_frame_among_good_ones_is_left_out():
    good, live = seen(render(bench())), seen(photo(bench()))
    black = np.zeros_like(good)
    for refs in ([black] + [good] * 4, [good] * 4 + [black]):
        ok, lines = compare_with_sim(live, refs)
        assert ok, lines
    assert "nothing in it" in compare_with_sim(live, [black, black])[1][1]


def test_a_dim_room_is_not_called_covered():
    # the default check calls a frame under a quarter of the reference's brightness covered; a
    # render is often that much brighter than a room
    ref, live = seen(render(bench())), seen(photo(bench(), light=0.2))
    assert live.mean() < 0.25 * ref.mean()
    ok, lines = compare_with_sim(live, [ref])
    assert ok, lines


def test_a_scene_too_plain_to_place_the_camera_never_passes():
    # an edge looks the same all along it, and a disc however it is turned: a camera moved that
    # way would read as unmoved
    yy, xx = np.mgrid[0:330, 0:440]
    strip = (yy > 160).astype(int) + (yy > 220)
    disc = ((yy - 165) ** 2 + (xx - 220) ** 2 < 60**2).astype(int)
    for where in (strip, (yy > 160).astype(int), disc):
        for move in ({}, {"dx": 0.1}, {"degrees": 8}):
            ok, lines = compare_with_sim(seen(photo(where), **move), [seen(render(where))])
            assert not ok and "moved" not in lines[1][:20], (move, lines)
    ok, lines = compare_with_sim(seen(photo(strip), dx=0.1), [seen(render(strip))])
    assert "too plain" in " ".join(lines), lines


def test_frames_of_another_size_compare_and_of_another_shape_do_not():
    big = np.kron(photo(bench()), np.ones((2, 2, 1), np.uint8))
    ref = seen(render(bench()))
    ok, lines = compare_with_sim(seen(big, size=(480, 640)), [ref])
    assert ok, lines
    ok, lines = compare_with_sim(seen(photo(bench()), size=(240, 240)), [ref])
    assert not ok and "240x240" in lines[1] and "320x240" in lines[1]


def test_several_episodes_keep_what_stays_put():
    # each first frame has the box somewhere else; the bench around it still lines up
    refs = []
    for i in range(5):
        where = bench()
        where[150 + 8 * i : 180 + 8 * i, 120 + 40 * i : 150 + 40 * i] = 11
        refs.append(seen(render(where)))
    assert compare_with_sim(seen(photo(bench())), refs)[0]
    assert not compare_with_sim(seen(photo(bench()), dx=0.06), refs)[0]


def test_episodes_that_do_not_share_one_view_are_not_averaged():
    # Found on a public simulated SO-101 dataset that moves the camera, the mat and the rack in
    # every episode: the average of its first frames read a 12° tilt that was not there.
    refs = [seen(render(bench(0)), dx=d, degrees=100 * d) for d in (-0.1, -0.05, 0.0, 0.05, 0.1)]
    ok, lines = compare_with_sim(seen(photo(bench(0))), refs)
    text = " ".join(lines)
    assert not ok and "don't start from one view" in text and "too far" not in text, lines


# --- the commands


def _files(tmp_path, **move):
    r, f = tmp_path / "render.npy", tmp_path / "live.npy"
    np.save(r, seen(render(bench())))
    np.save(f, seen(photo(bench()), **move))
    return str(r), str(f)


def test_guard_sim_ref_labels_plain_json_and_markdown(tmp_path, capsys):
    ref, live = _files(tmp_path)
    argv = ["guard", "--ref-image", ref, "--live-image", live]
    assert main(argv) == 1  # today's check, unchanged: the light differs
    assert LABEL not in capsys.readouterr().out
    assert main([*argv, "--json"]) == 1
    assert "mode" not in json.loads(capsys.readouterr().out)["checks"][0]
    argv.append("--sim-ref")
    assert main(argv) == 0
    assert LABEL in capsys.readouterr().out
    assert main([*argv, "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["checks"][0]
    assert entry["check"] == "view" and entry["ok"] and entry["mode"] == LABEL
    assert main([*argv, "--markdown"]) == 0
    assert f"**view** ({LABEL})" in capsys.readouterr().out


def test_guard_sim_ref_blocks_a_moved_camera(tmp_path, capsys):
    ref, live = _files(tmp_path, dx=0.08)
    mark = tmp_path / "ran"
    cmd = ["--", sys.executable, "-c", f"open({str(mark)!r}, 'w')"]
    assert main(["guard", "--ref-image", ref, "--live-image", live, "--sim-ref", *cmd]) == 1
    assert not mark.exists() and "8% of the image width" in capsys.readouterr().out


def test_a_snapshot_of_a_render_remembers_what_it_is(tmp_path, capsys):
    ref, live = _files(tmp_path)
    one, two = str(tmp_path / "one"), str(tmp_path / "two")
    assert main(["guard", "--save-ref", one, "--live-image", ref, "--sim-ref"]) == 0
    hint = capsys.readouterr().out.splitlines()[-1]
    assert "--capture INDEX" in hint and ref not in hint
    assert json.loads((tmp_path / "one" / "snapshot.json").read_text())["sim_ref"] is True
    assert main(["guard", "--ref", one, "--live-image", live]) == 0  # no flag needed
    assert LABEL in capsys.readouterr().out
    assert main(["guard", "--save-ref", two, "--capture", f"front={ref}", "--sim-ref"]) == 0
    assert "--capture front=INDEX" in capsys.readouterr().out
    assert main(["guard", "--ref", two, "--capture", f"front={live}"]) == 0
    assert "view (front): ok" in capsys.readouterr().out
    # a snapshot saved without the flag says nothing of it, and stays the default check
    plain = str(tmp_path / "plain")
    assert main(["guard", "--save-ref", plain, "--live-image", ref]) == 0
    assert "sim_ref" not in (tmp_path / "plain" / "snapshot.json").read_text()
    assert main(["guard", "--ref", plain, "--live-image", live]) == 1
    assert main(["guard", "--ref", plain, "--live-image", live, "--sim-ref"]) == 0


def test_a_real_reference_given_by_hand_is_not_relaxed_by_a_render_snapshot(tmp_path, capsys):
    ref, live = _files(tmp_path)
    snap, dim = str(tmp_path / "s"), tmp_path / "dim.npy"
    assert main(["guard", "--save-ref", snap, "--live-image", ref, "--sim-ref"]) == 0
    np.save(dim, (np.load(live) * 0.5).astype(np.uint8))  # the light went down since `live`
    argv = ["guard", "--ref", snap, "--ref-image", live, "--live-image", str(dim)]
    capsys.readouterr()
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "darker" in out and LABEL not in out


def test_sim_ref_without_a_camera_view_is_bad_input(tmp_path, capsys):
    cal = tmp_path / "c.json"
    cal.write_text("{}")
    assert main(["guard", "--calibration", str(cal), "--sim-ref"]) == 2
    assert "--sim-ref" in capsys.readouterr().err
    assert main(["guard", "--save-ref", str(tmp_path / "s"), "--calibration", str(cal),
                 "--sim-ref"]) == 2  # fmt: skip
    assert "--sim-ref" in capsys.readouterr().err and not (tmp_path / "s").exists()


def _sim_dataset(monkeypatch):
    from test_check_demos_cli import install

    frame = np.moveaxis(seen(render(bench())), -1, 0).astype(np.float32) / 255
    install(monkeypatch, cams=("front",), frames=[frame] * 8)


def test_check_view_sim_ref(monkeypatch, tmp_path, capsys):
    _sim_dataset(monkeypatch)
    for move, code in (({}, 0), ({"dx": 0.06}, 1)):
        _, live = _files(tmp_path, **move)
        assert main(["check-view", "owner/name", "--image", live, "--sim-ref"]) == code
        out = capsys.readouterr().out
        assert LABEL in out and "8 simulated episodes" in out
        assert ("6% of the image width" in out) == bool(code)
    assert main(["check-view", "owner/name", "--image", _files(tmp_path)[1]]) == 1
    assert LABEL not in capsys.readouterr().out  # without the flag: today's check


def test_check_view_sim_ref_fails_a_frozen_camera(monkeypatch, tmp_path, capsys):
    from test_guard_stream import _fake_camera

    _sim_dataset(monkeypatch)
    live = seen(photo(bench()))
    _fake_camera(monkeypatch, [live] * 200, 1 / 30)
    assert main(["check-view", "owner/name", "--capture", "0", "--sim-ref"]) == 1
    assert "frozen" in capsys.readouterr().out
    rng = np.random.default_rng(0)
    moving = [np.clip(live + rng.normal(0, 2, live.shape), 0, 255).astype(np.uint8)
              for _ in range(60)]  # fmt: skip
    _fake_camera(monkeypatch, moving, 1 / 30)
    assert main(["check-view", "owner/name", "--capture", "0", "--sim-ref"]) == 0

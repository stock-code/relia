"""Tester: check-demos finds episode videos whose length does not match their rows (a v3.0 -> v2.1
cut with `ffmpeg -ss ... -c copy` starts at the keyframe before the episode, NVIDIA/Isaac-GR00T
#828), and does not accuse good ones: LeRobot v3.0 files that hold many episodes, a video at
another frame rate, or one whose extra packets no player shows. Probes are faked, except in the
tests that cut real videos with ffmpeg."""

import json
import shutil
import subprocess

import pytest

from relia.checks import video_check
from relia.cli import main

TOP, WRIST = "observation.images.top", "observation.images.wrist"
PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def v21(tmp_path, lengths, cams=(TOP,), fps=30, **info):
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    features = {c: {"dtype": "video", "shape": [4, 4, 3]} for c in cams}
    features["action"] = {"dtype": "float32", "shape": [2]}
    info = {"codebase_version": "v2.1", "fps": fps, "chunks_size": 1000, "video_path": PATH,
            "total_episodes": len(lengths), "features": features, **info}  # fmt: skip
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": i, "tasks": ["t"], "length": n}) + "\n"
                for i, n in enumerate(lengths)))  # fmt: skip
    for i in range(len(lengths)):
        for c in cams:
            f = root / PATH.format(episode_chunk=0, video_key=c, episode_index=i)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"")
    return root


def probing(monkeypatch, seconds):
    """seconds: {(camera, episode): play time}, or a function of the path."""

    def probe(path):
        if callable(seconds):
            return seconds(path)
        return seconds[(path.parent.name, int(path.stem.split("_")[1]))]

    monkeypatch.setattr(video_check, "prober", lambda: ("ffprobe", probe))


def run(capsys, *argv):
    code = main(["check-demos", *map(str, argv)])
    out, err = capsys.readouterr()
    return code, out, err


# ---- v2.1: one video per episode ----------------------------------------------------------


def test_matching_videos_pass(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90, 75, 120])
    probing(monkeypatch, {(TOP, 0): 3.0, (TOP, 1): 2.5, (TOP, 2): 122 / 30})  # 2 frames is fine
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 0
    assert "3 of 3 episodes" in out and "within 2 frames" in out
    d = json.loads(run(capsys, root, "--videos-only", "--json")[1])
    assert d["exit_code"] == 0 and d["video_check"]["status"] == "ok"
    assert d["video_check"]["misaligned_episodes"] == []


def test_snapped_cuts_are_flagged_with_count_and_skew(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90, 75, 120, 60])
    probing(monkeypatch, {(TOP, 0): 3.0, (TOP, 1): 167 / 30, (TOP, 2): 185 / 30, (TOP, 3): 2.0})
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1
    assert "2 of 4 episodes" in out
    assert "top: 2/4" in out and "episode 1" in out and "92 frames (3.07 s) too long" in out
    assert "-c copy" in out and "-frames:v" in out  # the cause and the fix
    v = json.loads(run(capsys, root, "--videos-only", "--json")[1])["video_check"]
    assert v["status"] == "misaligned" and v["misaligned_episodes"] == [1, 2]
    (cam,) = v["cameras"]
    assert (cam["camera"], cam["misaligned"], cam["n"]) == (TOP, 2, 4)
    assert (cam["worst_episode"], cam["worst_frames"]) == (1, 92)
    code, card, _ = run(capsys, root, "--videos-only", "--markdown")
    assert code == 1 and "2 of 4 episodes" in card
    assert card.startswith("### relia check-demos: FAIL (video lengths only)")


def test_cameras_that_disagree_are_counted(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90, 90, 90], cams=(TOP, WRIST))
    long = 3 + 1.0
    probing(monkeypatch, {(TOP, 0): long, (WRIST, 0): long, (TOP, 1): long, (WRIST, 1): 3.0,
                          (TOP, 2): 3.0, (WRIST, 2): 3.0})  # fmt: skip
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1
    assert "2 of 3 episodes" in out and "top: 2/3" in out and "wrist: 1/3" in out
    assert "In 1 episode the cameras are off by different amounts" in out


def test_a_short_video_is_not_blamed_on_the_cut(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90, 90])
    probing(monkeypatch, {(TOP, 0): 2.0, (TOP, 1): 3.0})
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1 and "30 frames (1.00 s) too short" in out
    assert "-c copy" not in out


def test_a_video_at_another_frame_rate_is_judged_by_its_play_time(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [45], fps=15)  # 3 s of rows; a 30 fps video of 3 s holds 90 frames
    probing(monkeypatch, {(TOP, 0): 3.0})
    assert run(capsys, root, "--videos-only")[0] == 0


def test_missing_and_unreadable_videos_fail_and_are_not_counted_as_fine(
    tmp_path, monkeypatch, capsys
):
    root = v21(tmp_path, [90, 90, 90])
    (root / PATH.format(episode_chunk=0, video_key=TOP, episode_index=1)).unlink()
    probing(monkeypatch, lambda p: None if p.stem.endswith("2") else 3.0)
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1
    assert "2 videos are missing or can't be read" in out and "1 of 1 episodes" in out
    assert "on every camera" not in out


# ---- v3.0: many episodes in one file ------------------------------------------------------


def v30(tmp_path, episodes, fps=30, cams=(TOP,)):
    """episodes: (length, from, to) per episode, all in one file per camera."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root = tmp_path / "ds3"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    info = {"codebase_version": "v3.0", "fps": fps, "video_path": path,
            "total_episodes": len(episodes),
            "features": {c: {"dtype": "video", "shape": [4, 4, 3]} for c in cams}}  # fmt: skip
    (root / "meta/info.json").write_text(json.dumps(info))
    cols = {"episode_index": list(range(len(episodes))), "length": [e[0] for e in episodes]}
    for c in cams:
        cols |= {f"videos/{c}/chunk_index": [0] * len(episodes),
                 f"videos/{c}/file_index": [0] * len(episodes),
                 f"videos/{c}/from_timestamp": [e[1] for e in episodes],
                 f"videos/{c}/to_timestamp": [e[2] for e in episodes]}  # fmt: skip
        f = root / path.format(video_key=c, chunk_index=0, file_index=0)
        f.parent.mkdir(parents=True)
        f.write_bytes(b"")
    pq.write_table(pa.table(cols), root / "meta/episodes/chunk-000/file-000.parquet")
    return root


GOOD3 = [(90, 0.0, 3.0), (75, 3.0, 5.5), (120, 5.5, 9.5)]


def test_v30_file_of_many_episodes_is_not_a_false_alarm(tmp_path, monkeypatch, capsys):
    root = v30(tmp_path, GOOD3)
    probing(monkeypatch, lambda p: 9.5)
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 0 and "3 of 3 episodes" in out


def test_v30_span_that_disagrees_with_the_rows_is_flagged(tmp_path, monkeypatch, capsys):
    """A snapped v2.1 dataset converted to v3.0 keeps the long videos as long spans."""
    root = v30(tmp_path, [(90, 0.0, 3.0), (75, 3.0, 3 + 167 / 30), (120, 3 + 167 / 30, 12.6)])
    probing(monkeypatch, lambda p: 12.6)
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1 and "1 of 3 episodes" in out and "92 frames" in out


def test_v30_file_that_ends_before_its_episodes_is_flagged(tmp_path, monkeypatch, capsys):
    root = v30(tmp_path, GOOD3)
    probing(monkeypatch, lambda p: 5.0)
    d = json.loads(run(capsys, root, "--videos-only", "--json")[1])["video_check"]
    assert d["misaligned_episodes"] == [1, 2]  # 0.5 s short, and all 4 s missing
    assert d["cameras"][0]["worst_frames"] == -120


# ---- what can't be checked is said --------------------------------------------------------


def test_no_probe_is_a_note_not_a_pass(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90])
    monkeypatch.setattr(video_check, "prober", lambda: (None, None))
    code, out, err = run(capsys, root, "--videos-only")
    assert code == 2 and out == ""
    assert "ffprobe" in err and "relia-robotics[camera]" in err


@pytest.mark.parametrize(
    "argv, says",
    [(["owner/name", "--videos-only"], "local folder"),
     (["DS", "--videos-only", "--stats-only"], "pick one"),
     (["DS", "--videos-only", "--compare", "DS"], "--compare"),
     (["DS", "DS", "--videos-only"], "several datasets")],
)  # fmt: skip
def test_bad_input_is_exit_2(tmp_path, capsys, argv, says):
    root = v21(tmp_path, [90])
    code, _, err = run(capsys, *(str(root) if a == "DS" else a for a in argv))
    assert code == 2 and says in err


@pytest.mark.parametrize(
    "broken",
    [{"video_path": "videos/{nope}.mp4"}, {"fps": 0}, {"fps": None}, {"codebase_version": "x"},
     {"features": {"action": {"dtype": "float32", "shape": [2]}}}, {"video_path": None}],
)  # fmt: skip
def test_metadata_it_cannot_use_is_exit_2(tmp_path, monkeypatch, capsys, broken):
    root = v21(tmp_path, [90], **broken)
    probing(monkeypatch, lambda p: 3.0)
    code, out, err = run(capsys, root, "--videos-only")
    assert code == 2 and out == "" and err.startswith("relia: ")


@pytest.mark.parametrize("path", ["/etc/hosts", "../../x.mp4", "videos/../../x.mp4"])
def test_a_video_path_outside_the_dataset_is_never_opened(tmp_path, monkeypatch, capsys, path):
    root = v21(tmp_path, [90], video_path=path)
    probing(monkeypatch, lambda p: pytest.fail(f"opened {p}"))
    code, _, err = run(capsys, root, "--videos-only")
    assert code == 2 and "outside the dataset folder" in err


def test_videos_linked_from_the_hub_cache_are_inside(tmp_path, monkeypatch, capsys):
    """The Hub cache keeps a dataset's files as links to blobs beside it."""
    root = v21(tmp_path, [90])
    video = root / PATH.format(episode_chunk=0, video_key=TOP, episode_index=0)
    video.rename(tmp_path / "blob")
    video.symlink_to(tmp_path / "blob")
    probing(monkeypatch, {(TOP, 0): 3.0})
    assert run(capsys, root, "--videos-only")[0] == 0


def test_no_readable_video_is_not_worded_as_a_match(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90, 90])
    probing(monkeypatch, lambda p: None)
    code, out, _ = run(capsys, root, "--videos-only")
    assert code == 1 and "match their rows" not in out
    assert out.startswith("Videos: none of the 2 videos could be read")


# ---- the full check -----------------------------------------------------------------------


def test_v21_folder_reports_bad_videos_instead_of_only_refusing(tmp_path, monkeypatch, capsys):
    """lerobot can't open v2.1, but converting misaligned videos to v3.0 keeps them misaligned."""
    root = v21(tmp_path, [90, 75])
    probing(monkeypatch, {(TOP, 0): 3.0, (TOP, 1): 167 / 30})
    code, out, _ = run(capsys, root)
    assert code == 1 and "1 of 2 episodes" in out and "themselves were not checked" in out
    assert "Fix the videos before converting" in out
    d = json.loads(run(capsys, root, "--json")[1])
    assert d["exit_code"] == 1 and d["video_check"]["misaligned_episodes"] == [1]


def test_v21_folder_with_good_videos_is_still_refused(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90])
    probing(monkeypatch, {(TOP, 0): 3.0})
    assert run(capsys, root)[0] == 2


def full(monkeypatch, root, **kw):
    from test_check_demos_cli import FakeDS, install

    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"], **kw)
    monkeypatch.setattr(FakeDS, "root", root, raising=False)


def test_full_run_adds_the_video_check(tmp_path, monkeypatch, capsys):
    root = v30(tmp_path, [(90, 0.0, 3.0), (75, 3.0, 8.0)])
    full(monkeypatch, root)
    probing(monkeypatch, lambda p: 8.0)
    code, out, _ = run(capsys, "owner/name")
    assert code == 1 and "1 of 2 episodes" in out
    d = json.loads(run(capsys, "owner/name", "--json")[1])
    assert d["video_check"]["status"] == "misaligned" and d["exit_code"] == 1
    d = json.loads(run(capsys, "owner/name", "--json", "--camera", "all")[1])
    assert d["video_check"]["status"] == "misaligned" and d["exit_code"] == 1
    card = run(capsys, "owner/name", "--markdown")[1]
    assert "FAIL" in card and "1 of 2 episodes" in card


def test_full_run_without_a_probe_says_so_and_does_not_fail(tmp_path, monkeypatch, capsys):
    root = v30(tmp_path, GOOD3)
    full(monkeypatch, root)
    monkeypatch.setattr(video_check, "prober", lambda: (None, None))
    code, out, _ = run(capsys, "owner/name")
    assert code == 0
    assert [x for x in out.splitlines() if x.startswith("Videos: not checked")]


def test_stats_only_never_touches_videos(tmp_path, monkeypatch, capsys):
    root = v21(tmp_path, [90])
    (root / "meta/stats.json").write_text(json.dumps({"action": {"mean": [0, 0], "std": [1, 1]}}))
    monkeypatch.setattr(video_check, "prober", lambda: pytest.fail("probed a video"))
    assert "video" not in run(capsys, root, "--stats-only")[1].lower()


# ---- real videos --------------------------------------------------------------------------

ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg"
)


def cut(root, *flags_before, after=()):
    """Three episodes cut from one 30 fps video with a keyframe every 100 frames."""
    src = root / "src.mp4"
    make = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run([*make, "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30", "-frames:v", "285",
                    "-c:v", "libx264", "-g", "100", "-keyint_min", "100", "-sc_threshold", "0",
                    "-pix_fmt", "yuv420p", str(src)], check=True)  # fmt: skip
    for i, (start, secs) in enumerate([(0, 3), (3, 2.5), (5.5, 4)]):
        dst = root / PATH.format(episode_chunk=0, video_key=TOP, episode_index=i)
        at = ["-ss", str(start)]
        where = [*at, "-i", str(src)] if not after else ["-i", str(src), *at]
        subprocess.run([*make, *where, "-t", str(secs), *(after or flags_before), str(dst)],
                       check=True)  # fmt: skip


def with_cv2():
    pytest.importorskip("cv2")
    return "cv2", video_check.cv2_seconds


@ffmpeg
@pytest.mark.parametrize("tool", ["ffprobe", "cv2"])
def test_real_cuts(tmp_path, monkeypatch, tool):
    root = v21(tmp_path, [90, 75, 120])
    if tool == "cv2":
        found = with_cv2()
        monkeypatch.setattr(video_check, "prober", lambda: found)
    # the converter's own command: extra frames that every player shows
    cut(root, "-c", "copy", "-avoid_negative_ts", "1")
    d = video_check.check(root)
    assert d["tool"] == tool and d["misaligned_episodes"] == [1, 2]
    assert d["cameras"][0]["worst_frames"] == 92
    # re-encoded: every episode matches
    cut(root, after=("-c:v", "libx264", "-pix_fmt", "yuv420p"))
    assert video_check.check(root)["status"] == "ok"
    # without -avoid_negative_ts the same extra packets are hidden by an edit list: the file holds
    # 167 frames for 75 rows, but a decoder shows 77
    cut(root, "-c", "copy")
    assert video_check.check(root)["misaligned_episodes"] == []

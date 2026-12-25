"""Do a LeRobot dataset's videos match its rows? Each episode's play time against its row count.

The trap: cutting LeRobot v3.0 files into v2.1 episodes with `ffmpeg -ss START ... -c copy` starts
each cut at the keyframe before START, so an episode's video opens with frames of the episode
before it and is too long (NVIDIA/Isaac-GR00T#828). Training reads frames by timestamp, so every
image is late against state and action, and nothing fails.

Play time, not the frame count in the file: a cut can also hide those extra packets behind an edit
list, which players and training loaders follow, and that video is fine. So a file with hidden
frames is decoded and the frames it shows are counted. OpenCV can't tell which those are, so it
decodes any file that looks wrong. No torch, no lerobot. v3.0 episode tables are parquet and need
pyarrow, which lerobot brings.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from relia.core.install import install_hint

TOLERANCE = 2  # frames; a clean stream-copied cut can carry this many from B-frame reordering
NEEDS = "it needs ffprobe on the PATH (it comes with ffmpeg) or OpenCV: "
FIX = (
    "Extra frames usually come from a cut made with `ffmpeg -ss START -i SRC ... -c copy`: it "
    "starts at the keyframe before the episode, so the extra frames come first and every image is "
    "late against state and action, with no error in training (NVIDIA/Isaac-GR00T#828). Cut again "
    "from the source with re-encoding: ffmpeg -i SRC -ss START -frames:v ROWS -c:v libx264 "
    "-pix_fmt yuv420p OUT"
)


def _ffprobe(path: Path, *flags: str) -> dict:
    fields = "stream=duration,nb_frames,nb_read_frames,avg_frame_rate:format=duration"
    cmd = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", *flags, "-select_streams",
           "v:0", "-show_entries", fields, "-of", "json", f"file:{path}"]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=True).stdout
    d = json.loads(out)
    return {**d.get("format", {}), **d["streams"][0]}  # no video stream: unreadable


def ffprobe_seconds(path: Path) -> float | None:
    """A video's play time, None when ffprobe can't read it: from the header, or from the frames
    it shows when the header holds more frames than the play time (an edit list hides some)."""
    try:
        d = _ffprobe(path)
        seconds = float(d["duration"])
        try:
            rate = float(Fraction(d["avg_frame_rate"]))
            hidden = int(d["nb_frames"]) / rate - seconds
        except (KeyError, ValueError, ZeroDivisionError):  # not every container counts frames
            return seconds
        if hidden * rate > 1:
            return int(_ffprobe(path, "-count_frames")["nb_read_frames"]) / rate
        return seconds
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return None  # ("N/A" is a ValueError)


def cv2_seconds(path: Path, decode: bool = False) -> float | None:
    """A video's play time from OpenCV: its frame count over its frame rate. With `decode`, the
    frames it really shows are counted (the header also counts frames an edit list hides)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not fps > 0 or not n > 0:
            return None
        if decode:
            n = 0
            while cap.grab():
                n += 1
        return n / fps
    finally:
        cap.release()


def prober():
    """(tool name, path -> seconds), or (None, None) when this machine has neither tool."""
    if shutil.which("ffprobe"):
        return "ffprobe", ffprobe_seconds
    try:
        import cv2  # noqa: F401
    except ImportError:
        return None, None
    return "cv2", cv2_seconds


def _info(root: Path) -> tuple[dict, int]:
    """(meta/info.json, major format version); ValueError when it can't be used."""
    try:
        info = json.loads((root / "meta/info.json").read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"no readable meta/info.json ({e})") from None
    try:
        major = int(str(info["codebase_version"]).lstrip("v").split(".")[0])
        fps = float(info["fps"])
        if not (fps > 0 and math.isfinite(fps)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("meta/info.json has no usable codebase_version and fps") from None
    return info, major


def _path(root: Path, info: dict, **at) -> Path:
    """A video named by the dataset's own metadata, which may come from anyone: never a path
    outside the folder. Judged by name, since the Hub cache links its files to blobs elsewhere."""
    try:
        inside = os.path.normpath(info["video_path"].format(**at))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        raise ValueError(
            f"meta/info.json's video_path can't be used: {info.get('video_path')!r}"
        ) from None
    if os.path.isabs(inside) or inside.split(os.sep)[0] == os.pardir:
        raise ValueError(
            f"meta/info.json's video_path is outside the dataset folder: {info['video_path']!r}"
        )
    return root / inside


def _clips_v2(root: Path, info: dict, cams: list[str]) -> list[dict]:
    """v2.x: one video per episode and camera; lengths from meta/episodes.jsonl."""
    clips = []
    try:
        lines = (root / "meta/episodes.jsonl").read_text().splitlines()
        eps = [(int(e["episode_index"]), int(e["length"]))
               for e in (json.loads(x) for x in lines if x.strip())]  # fmt: skip
        size = int(info.get("chunks_size") or 1000)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"no readable meta/episodes.jsonl ({e})") from None
    for i, n in eps:
        for c in cams:
            at = {"episode_chunk": i // size, "video_key": c, "episode_index": i}
            clips.append({"episode": i, "camera": c, "rows": n, "path": _path(root, info, **at)})
    return clips


def _clips_v3(root: Path, info: dict, cams: list[str]) -> list[dict]:
    """v3.0: files that hold many episodes; each episode's span from meta/episodes/*.parquet."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ValueError(
            "a LeRobot v3.0 dataset keeps its episode table in parquet: this needs pyarrow: "
            + install_hint(lib="pyarrow")
        ) from None
    fields = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    want = ["episode_index", "length", *(f"videos/{c}/{f}" for c in cams for f in fields)]
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise ValueError("no meta/episodes/*.parquet")
    clips = []
    for f in files:
        try:
            rows = pq.ParquetFile(f).read(columns=want).to_pylist()
        except (OSError, ValueError) as e:  # pyarrow's errors are both
            raise ValueError(f"can't read {f.relative_to(root)} ({e})") from None
        for r in rows:
            if missing := [k for k in want if r.get(k) is None]:
                raise ValueError(f"{f.relative_to(root)} has no {missing[0]}")
            for c in cams:
                chunk, file, start, end = (r[f"videos/{c}/{x}"] for x in fields)
                path = _path(root, info, video_key=c, chunk_index=chunk, file_index=file)
                clips.append({"episode": r["episode_index"], "camera": c, "rows": r["length"],
                              "path": path, "start": start, "end": end})  # fmt: skip
    return clips


def _off(clip: dict, seconds: float | None, fps: float) -> int:
    """Frames too many (+) or too few (-) for this episode's rows. A v3.0 episode has the span the
    table gives it, less what lies past the end of its file (not looked at when unmeasured)."""
    if "start" not in clip:
        return round(seconds * fps - clip["rows"])
    end = clip["end"]
    if seconds is not None and (end - seconds) * fps > TOLERANCE:
        end = max(seconds, clip["start"])
    return round((end - clip["start"]) * fps - clip["rows"])


def check(root: str | Path) -> dict:
    """The report for a local dataset. ValueError when there is nothing it can check, saying why."""
    root = Path(root)
    info, major = _info(root)
    fps = float(info["fps"])
    features = info.get("features")
    features = features if isinstance(features, dict) else {}
    cams = sorted(k for k, f in features.items() if isinstance(f, dict)
                  and f.get("dtype") == "video")  # fmt: skip
    if not cams:
        raise ValueError("this dataset has no videos (no feature with dtype video)")
    clips = (_clips_v3 if major >= 3 else _clips_v2)(root, info, cams)
    if not clips:
        raise ValueError("this dataset lists no episodes")
    tool, probe = prober()
    if tool is None and major < 3:
        raise ValueError(NEEDS + install_hint("camera"))

    paths = list(dict.fromkeys(c["path"] for c in clips))
    seconds: dict[Path, float | None] = {}
    if tool is not None:
        with ThreadPoolExecutor(8) as pool:
            seconds = dict(zip(paths, pool.map(lambda p: probe(p) if p.is_file() else None, paths),
                               strict=True))  # fmt: skip
    unread = [p for p in seconds if seconds[p] is None]
    measured = [c for c in clips if tool is None or seconds[c["path"]] is not None]
    for c in measured:
        c["off"] = _off(c, seconds.get(c["path"]), fps)
        if tool == "cv2" and major < 3 and abs(c["off"]) > TOLERANCE:
            c["off"] = _off(c, cv2_seconds(c["path"], decode=True) or 0.0, fps)

    by_ep: dict[int, list[int]] = {}
    for c in measured:
        by_ep.setdefault(c["episode"], []).append(c["off"])
    bad = sorted(e for e, xs in by_ep.items() if any(abs(x) > TOLERANCE for x in xs))
    rows = []
    for cam in cams:
        mine = [c for c in measured if c["camera"] == cam]
        worst = max(mine, key=lambda c: abs(c["off"]), default=None)
        rows.append({"camera": cam, "n": len(mine),
                     "misaligned": sum(abs(c["off"]) > TOLERANCE for c in mine),
                     "worst_episode": worst and worst["episode"],
                     "worst_frames": worst and worst["off"],
                     "worst_seconds": worst and round(worst["off"] / fps, 3)})  # fmt: skip
    status = "misaligned" if bad else "unreadable" if unread else "ok"
    out = {
        "status": status,
        "tool": tool,
        "tolerance_frames": TOLERANCE,
        "episodes": len(by_ep),
        "misaligned_episodes": bad,
        "cameras": rows,
        "cameras_disagree": sum(max(xs) - min(xs) > TOLERANCE for xs in by_ep.values()),
        "too_long": any(c["off"] > TOLERANCE for c in measured),
        "unreadable": [str(p.relative_to(root)) for p in unread],
    }
    return {**out, "text": lines(out)}


def not_checked(reason: str) -> dict:
    return {"status": "not checked", "reason": reason,
            "text": [f"Videos: not checked ({reason})."]}  # fmt: skip


def lines(d: dict) -> list[str]:
    """The report in words: a headline, then one line per thing to know."""
    n, k = d["episodes"], len(d["misaligned_episodes"])
    if k:
        out = [f"Videos: {k} of {n} episodes measured have a video whose length does not match "
               f"their rows (more than {TOLERANCE} frames off)."]  # fmt: skip
    elif not n:
        out = [f"Videos: none of the {len(d['unreadable'])} videos could be read."]
    elif d["tool"] is None:
        out = [f"Videos: not checked ({NEEDS}{install_hint('camera')}). "
               f"The episode table gives each of the {n} episodes "
               "the length of its rows."]  # fmt: skip
    else:
        where = "in the videos that could be read" if d["unreadable"] else "on every camera"
        out = [f"Videos: {n} of {n} episodes match their rows {where} (within {TOLERANCE} "
               "frames)."]  # fmt: skip
    for c in d["cameras"]:
        if c["misaligned"]:
            off = c["worst_frames"]
            out.append(
                f"{c['camera'].split('.')[-1]}: {c['misaligned']}/{c['n']} episodes; the furthest "
                f"is episode {c['worst_episode']}, {abs(off)} frames "
                f"({abs(c['worst_seconds']):.2f} s) too {'long' if off > 0 else 'short'}."
            )
    if k and (m := d["cameras_disagree"]):
        out.append(f"In {m} episode{'s' * (m != 1)} the cameras are off by different amounts, so "
                   "they are out of step with each other too.")  # fmt: skip
    if u := d["unreadable"]:
        some = ", ".join(u[:3]) + (", ..." if len(u) > 3 else "")
        out.append(
            f"{len(u)} video{'s are' if len(u) != 1 else ' is'} missing or can't be read, so not "
            f"measured: {some}."
        )
    if d["too_long"]:
        out.append(FIX)
    if k and d["tool"] is None:
        out.append(
            "The video files were not measured, only the episode table: "
            f"{NEEDS}{install_hint('camera')}"
        )
    if n and not k:
        out.append("Not checked: a shift that leaves a video's length unchanged.")
    return out


def failed(d: dict) -> bool:
    return d["status"] in ("misaligned", "unreadable")

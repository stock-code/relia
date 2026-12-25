"""relia guard's checks: calibration, camera view, robot inputs and the lerobot-eval command,
each run only when asked for. Bad input raises ValueError; the CLI turns it into exit 2."""

from __future__ import annotations

import re

from relia.checks.calibration import check_file
from relia.checks.camera import (
    FROZEN_RUN,
    grab_stream,
    read_frame,
    resize,
    write_image,
)
from relia.checks.robot_check import report_policies
from relia.core.install import install_hint


def run_checks(args) -> list[dict]:
    """Each requested pre-run check: {"check", "ok", "lines"}. Bad input raises ValueError."""
    import io
    from contextlib import redirect_stdout

    out = []
    min_fps = getattr(args, "min_fps", None)
    if args.calibration_ref and not args.calibration:
        raise ValueError("--calibration-ref needs --calibration (the current calibration file)")
    if args.calibration:
        lines, ok = check_file(args.calibration, args.calibration_ref, args.tolerance)
        out.append({"check": "calibration", "ok": ok, "lines": lines})
    if args.ref_image:
        if not args.live_image and args.capture is None:
            raise ValueError("--ref-image needs a live frame: --live-image FILE or --capture INDEX")
        stream = None
        try:
            ref = read_frame(args.ref_image)
            if args.live_image:
                live = read_frame(args.live_image)
            else:
                live, stream = _grab(str(args.capture), (ref.shape[1], ref.shape[0]))
        except OSError as exc:
            raise ValueError(f"can't read a frame: {exc}") from None
        out.append(_view_entry("view", ref, live, args))
        if args.capture is not None:
            out.extend(_stream_check(None, str(args.capture), stream, min_fps))
    for name, ref_path, source in getattr(args, "view_refs", None) or []:
        try:
            ref = read_frame(ref_path)
            live, stream = _grab(source, (ref.shape[1], ref.shape[0]))
        except OSError as exc:
            raise ValueError(f"camera {name}: can't read a frame: {exc}") from None
        out.append(_view_entry(f"view ({name})", ref, live, args))
        out.extend(_stream_check(name, source, stream, min_fps))
    if args.policy:
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                ok = report_policies(args.policy, args.camera, args.rename_map or "")
        except (OSError, ValueError) as exc:
            raise ValueError(f"can't read --policy: {exc}") from None
        out.append({"check": "robot", "ok": ok, "lines": buf.getvalue().splitlines()})
    if args.eval_cmd:
        import shlex

        from relia.checks.preflight import load_config, parse, preflight

        try:
            cmd = shlex.split(args.eval_cmd)
            flags = parse(cmd)
            path = flags.get("policy.path") or flags.get("model.repo_or_path")
            if not path:
                raise ValueError("--eval-cmd needs the command's --policy.path to read its config")
            warnings = preflight(cmd, load_config(path))
        except OSError as exc:
            raise ValueError(f"--eval-cmd: {exc}") from None
        out.append({"check": "eval", "ok": not warnings, "lines": [w.line() for w in warnings]})
    if getattr(args, "server", None):
        out.append(_server(args))
    return out


def _server(args) -> dict:
    """The server check: the policy server probed as check-server does, with its report's
    latency, deadline and action fields in the entry. Can't be probed: ValueError (exit 2)."""
    from relia.checks import server_check as sc

    obs = args.server_settings[1]
    try:
        rep = sc.run(
            args.server, n=args.server_n, warmup=2, obs=obs, timeout=args.server_timeout,
            deadline_ms=args.server_settings[0], sensitivity=True,
            bounds=getattr(args, "server_bounds", None),
            wait=getattr(args, "server_wait", None) or 0.0,
            fps=getattr(args, "fps", None), chunk_size=getattr(args, "chunk_size", None),
        )  # fmt: skip
    except sc.ServerError as exc:
        raise ValueError("--server " + sc.failure(args.server, exc, obs, "server-")) from None
    lines = [x for x in sc.lines(rep, "server-") if not x.startswith("Verdict:")]
    entry = {"check": "server", "ok": rep["verdict"] == "ok", "lines": lines,
             **{k: v for k, v in rep.items() if k != "verdict"}}  # fmt: skip
    saved = getattr(args, "server_ref", None)
    if saved:
        diff = server_diff(saved, server_contract(rep))
        entry["server_diff"] = diff
        entry["baseline_p95_ms"] = saved.get("p95_ms")
        for x in diff:
            what = "changed since the snapshot" if x["blocking"] else "differs from the snapshot"
            lines.append(f"{x['field']} {what}: {x['saved']} then, {x['now']} now")
        if any(x["blocking"] for x in diff):
            entry["ok"] = False
            lines.append(
                "the server is not the one the snapshot recorded: a swapped checkpoint or "
                "config sends actions the robot was not set up for"
            )
        base, now = saved.get("p95_ms"), rep["latency_ms"]["p95"]
        if base:
            lines.append(f"p95 {now:.1f} ms now vs {base:.1f} ms in the snapshot"
                         + (" (slower by more than half)" if now > 1.5 * base else ""))  # fmt: skip
    return entry


# A changed field here means another server (or checkpoint) than the one recorded: block.
CONTRACT_FIELDS = ("protocol", "action_shape", "action_keys")


def server_contract(rep: dict) -> dict:
    """What a snapshot keeps of a server probe. Metadata is scrubbed of RELIA_SERVER_TOKEN
    (check-server scrubs it too; done again here since this one is written to disk)."""
    from relia.checks import server_check as sc

    meta = sc._scrub(rep.get("server_metadata") or {})
    keys = meta.get("action_keys") if isinstance(meta, dict) else None
    return {
        "protocol": rep["transport"], "action_shape": rep["action_shape"],
        "action_keys": keys, "server_metadata": meta,
        "p95_ms": rep["latency_ms"]["p95"], "deadline_ms": rep["deadline_ms"],
    }  # fmt: skip


def server_diff(saved: dict, now: dict) -> list[dict]:
    """Fields that differ: the contract ones block; metadata changes are only reported."""
    out = [
        {"field": f, "saved": saved.get(f), "now": now.get(f), "blocking": True}
        for f in CONTRACT_FIELDS
        if saved.get(f) != now.get(f)
    ]
    a, b = saved.get("server_metadata") or {}, now.get("server_metadata") or {}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k != "action_keys" and a.get(k) != b.get(k):
                out.append({"field": f"server_metadata.{k}", "saved": a.get(k),
                            "now": b.get(k), "blocking": False})  # fmt: skip
    elif a != b:
        out.append({"field": "server_metadata", "saved": a, "now": b, "blocking": False})
    return out


def _view_entry(check: str, ref, live, args) -> dict:
    """One camera's view check; with --sim-ref the reference is a simulator's render, and the
    entry's `mode` says that only structure was compared."""
    if not getattr(args, "sim_ref", False):
        ok, lines = _compare(ref, live)
        return {"check": check, "ok": ok, "lines": lines}
    from relia.checks.sim_view import LABEL, compare_with_sim

    ok, lines = compare_with_sim(live, [ref])
    return {"check": check, "ok": ok, "mode": LABEL, "lines": lines}


def _compare(ref, live) -> tuple[bool, list[str]]:
    """The view check of one camera: a live frame against its reference."""
    from relia.checks.view_check import blank, check_view, compare_view

    notes = []
    if live.shape[:2] != ref.shape[:2]:
        (lh, lw), (h, w) = live.shape[:2], ref.shape[:2]
        notes.append(f"the live frame is {lw}x{lh} and the reference {w}x{h}: resized to "
                     f"{w}x{h} to compare")  # fmt: skip
        if abs((lw / lh) / (w / h) - 1) > 0.05:
            notes.append(
                "another shape, so the frame is stretched and the shift and zoom below are "
                f"not trustworthy: set the camera to {w}x{h}, as the reference"
            )
        live = resize(live, w, h)
    v = compare_view(live, ref)
    warnings = check_view(v)
    measured = (
        "view: no picture to measure"
        if blank(v)
        else f"view: moved {v.dx:+.1%} of the width, {v.dy:+.1%} of the height; tilted "
        f"{v.degrees:+.1f}°; {v.scale:.0%} of the reference size; brightness {v.light:.0%}"
    )
    lines = [*notes, measured, *(w_.line() for w_ in warnings)]
    return not warnings, lines


def _grab(source: str, size: tuple[int, int] | None = None):
    """(frame, stream stats) from a camera's SOURCE: a saved frame file (stats None), else an
    OpenCV camera, device or video. A file is not a live stream, so it gets no stats."""
    from pathlib import Path

    if Path(source).is_file() and Path(source).suffix.lower() in (".npy", ".png", ".jpg", ".jpeg"):
        return read_frame(source), None
    try:
        frame, stats = grab_stream(str(source), size)
    except ModuleNotFoundError:
        raise ValueError(f"--capture needs OpenCV: {install_hint('camera')}") from None
    return frame, (None if Path(source).is_file() else stats)


def _frozen(stats) -> str | None:
    """Why a live stream is frozen, or None."""
    if stats is None or stats["identical_run"] < FROZEN_RUN:
        return None
    return (
        f"frozen: {stats['identical_run']} identical frames in a row, so the camera keeps "
        "sending one picture while it looks connected. Unplug and replug it, or close other "
        "apps using it"
    )


def _stream_check(name: str | None, source: str, stats, min_fps: float | None) -> list[dict]:
    """The stream check of one camera, from its warm-up reads: frozen always fails; below
    --min-fps fails when asked. A saved frame is no stream: noted only when --min-fps asks."""
    check = "stream" if name is None else f"stream ({name})"
    if stats is None:
        if min_fps is None:
            return []
        line = f"not measured: {source} is a saved frame or video, not a live camera"
        return [{"check": check, "ok": True, "fps": None, "lines": [line]}]
    fps = stats["fps"]
    rate = "frame rate not measured" if fps is None else f"{fps:.1f} fps"
    lines = [f"camera {source}: {stats['frames_read']} frames in {stats['elapsed_s']:.2f} s "
             f"of warm-up, {rate}"]  # fmt: skip
    if frozen := _frozen(stats):
        lines.append(frozen)
    slow = min_fps is not None and (fps is None or fps < min_fps)
    if slow:
        lines.append(
            f"slow: {rate} measured, below --min-fps {min_fps:g}: a policy run at "
            f"{min_fps:g} fps would act on stale frames. Check the USB port or hub, the "
            "resolution and the camera's frame-rate setting"
        )
    ok = not (frozen or slow)
    return [{"check": check, "ok": ok, "fps": fps, "lines": lines,
             "frames": stats["frames_read"], "identical_run": stats["identical_run"]}]  # fmt: skip


def _refuse_frozen(stats, source: str) -> None:
    if frozen := _frozen(stats):
        raise ValueError(f"{source}: {frozen}. Nothing was saved")


def parse_captures(values: list[str] | None) -> list[tuple[str | None, str]]:
    """--capture values: one unnamed SOURCE, or NAME=SOURCE per camera. ValueError otherwise."""
    caps = []
    for v in values or []:
        name, sep, source = v.partition("=")
        if sep and not (name and source):
            raise ValueError(f"--capture {v}: write NAME=SOURCE, e.g. front=0")
        if sep and not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            # the name becomes a file name in the snapshot (ref_<name>.npy)
            raise ValueError(f"--capture {v}: a camera name is letters, digits, _ or - only")
        caps.append((name, source) if sep else (None, v))
    named = [n for n, _ in caps if n]
    if named and len(named) != len(caps):
        raise ValueError("--capture: name every camera (front=0 wrist=1) or give just one index")
    if not named and len(caps) > 1:
        raise ValueError("several --capture need names: --capture front=0 --capture wrist=1")
    if len(set(named)) != len(named):
        raise ValueError(f"--capture: a camera name is repeated ({', '.join(named)})")
    return caps


SNAPSHOT = "snapshot.json"
_SNAPSHOT_FILES = ("calibration.json", "ref.npy", "ref.png")


def _refuse_blank(frame, source: str) -> None:
    from relia.checks.view_check import BLANK_MEAN, BLANK_STD, _gray

    g = _gray(frame)
    if g.mean() < BLANK_MEAN or g.std() < BLANK_STD:
        raise ValueError(
            f"the frame from {source} looks covered, dark or blank (mean brightness "
            f"{g.mean():.0f} and spread {g.std():.0f} of 255), so nothing was saved: every "
            "later session would be compared with it. Uncover the lens and light the scene "
            "as when recording; if it is uncovered, try another --capture index"
        )


def save_snapshot(args) -> dict:
    """`--save-ref DIR`: keep the calibration and a camera frame as they are now (after
    recording the demos), so later sessions compare with them by `--ref DIR`. lerobot-calibrate
    rewrites its file in place, so the copy is the only record of the recorded calibration."""
    import json
    import shutil
    from datetime import UTC, datetime
    from pathlib import Path

    import numpy as np

    named = getattr(args, "captures", None) or []
    server = getattr(args, "server", None)
    if not (args.calibration or args.live_image or args.capture is not None or named or server):
        raise ValueError(
            "--save-ref needs something to keep: --calibration FILE, a camera frame "
            "(--live-image FILE, --capture INDEX, or --capture NAME=SOURCE per camera) and/or "
            "--server URL"
        )
    out = Path(args.save_ref)
    if (out / SNAPSHOT).exists() and not args.force:
        raise ValueError(
            f"{out} already holds a snapshot; it is the baseline later sessions compare with, so "
            "it is not replaced: pass --force to replace it, or choose another folder"
        )
    if args.calibration:
        try:
            cal = json.loads(Path(args.calibration).read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"can't read --calibration: {exc}") from None
        if not isinstance(cal, dict) or not cal:
            raise ValueError(f"{args.calibration} is not a lerobot calibration (a JSON object)")
    frame, source = None, None
    if args.live_image or args.capture is not None:
        source = args.live_image or f"camera {args.capture}"
        try:
            if args.live_image:
                frame = read_frame(args.live_image)
            else:
                frame, stream = _grab(str(args.capture))
                _refuse_frozen(stream, source)
        except OSError as exc:
            raise ValueError(f"can't read a frame: {exc}") from None
        _refuse_blank(frame, source)
    frames = {}  # named cameras: every frame is read and checked before anything is written
    for name, src in named:
        try:
            frames[name], stream = _grab(src)
        except OSError as exc:
            raise ValueError(f"camera {name}: can't read a frame: {exc}") from None
        _refuse_frozen(stream, f"camera {name} ({src})")
        _refuse_blank(frames[name], f"camera {name} ({src})")
    contract = None
    if server:  # probed before anything is written: a bad server never becomes the baseline
        entry = _server(args)
        if not entry["ok"]:
            raise ValueError(
                f"the server at {server} failed its check, so nothing was saved: every later "
                "session would be compared with it. "
                + "; ".join(entry.get("problems") or ["see relia check-server"])
            )
        contract = server_contract(entry)
    out.mkdir(parents=True, exist_ok=True)
    for name in _SNAPSHOT_FILES:  # --force: nothing of the old snapshot may outlive it
        (out / name).unlink(missing_ok=True)
    for old in [*out.glob("ref_*.npy"), *out.glob("ref_*.png")]:
        old.unlink()
    files = []
    meta = {"created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if getattr(args, "sim_ref", False):
        meta["sim_ref"] = True
    if args.calibration:
        shutil.copyfile(args.calibration, out / "calibration.json")
        files.append("calibration.json")
        meta["calibration_source"] = str(args.calibration)
    if frame is not None:
        np.save(out / "ref.npy", frame)
        files.append("ref.npy")
        if write_image(out / "ref.png", frame):  # to look at; ref.npy is what's read
            files.append("ref.png")
        meta["camera_source"] = str(source)
        meta["frame_shape"] = list(frame.shape)
    if frames:
        meta["cameras"] = {}
        for (name, src), img in zip(named, frames.values(), strict=True):
            np.save(out / f"ref_{name}.npy", img)
            files.append(f"ref_{name}.npy")
            if write_image(out / f"ref_{name}.png", img):
                files.append(f"ref_{name}.png")
            meta["cameras"][name] = {"source": str(src), "frame_shape": list(img.shape),
                                     "file": f"ref_{name}.npy"}  # fmt: skip
    if contract is not None:
        meta["server"] = contract
    (out / SNAPSHOT).write_text(json.dumps(meta, indent=2) + "\n")
    return {"saved": str(out), "files": [*files, SNAPSHOT], "snapshot": meta}


def use_snapshot(args) -> None:
    """`--ref DIR`: the snapshot's calibration and frame stand in for --calibration-ref and
    --ref-image (unless those are given), for whatever is checked now. Bad input: ValueError."""
    from pathlib import Path

    d = Path(args.ref)
    if not (d / SNAPSHOT).is_file():
        raise ValueError(
            f"no snapshot in {d}: make one after recording, with relia guard --save-ref {d} "
            "--calibration FILE --capture INDEX"
        )
    import json

    named = getattr(args, "captures", None) or []
    snap = json.loads((d / SNAPSHOT).read_text())
    cams = snap.get("cameras") or {}
    if snap.get("sim_ref") and not args.ref_image:
        args.sim_ref = True  # the snapshot's frame is a render: compared as one, flag or no flag
    if getattr(args, "server", None) and snap.get("server"):
        args.server_ref = snap["server"]
        overridden = any(getattr(args, f, None) is not None
                         for f in ("fps", "chunk_size", "deadline_ms"))  # fmt: skip
        saved_deadline = snap["server"].get("deadline_ms")
        if not overridden and saved_deadline is not None:
            args.server_settings = (saved_deadline, args.server_settings[1])
    if named:
        if not cams:
            raise ValueError(
                f"the snapshot in {d} holds one camera frame, not named cameras: compare it "
                "with one --capture INDEX, or save a new snapshot with --capture NAME=SOURCE"
            )
        given = [n for n, _ in named]
        if sorted(given) != sorted(cams):
            raise ValueError(
                f"camera names differ: the snapshot in {d} has {', '.join(sorted(cams))}; "
                f"--capture gives {', '.join(given)}"
            )
        args.view_refs = [(n, str(d / cams[n]["file"]), src) for n, src in named]
    live = bool(args.live_image) or args.capture is not None
    if cams and live:
        raise ValueError(
            f"the snapshot in {d} holds named cameras ({', '.join(sorted(cams))}): pass "
            + " ".join(f"--capture {n}=INDEX" for n in sorted(cams))
        )
    if not (args.calibration or live or named or getattr(args, "server", None)):
        raise ValueError(
            "--ref needs something to compare with the snapshot: --calibration FILE (the "
            "current one), a live frame (--live-image FILE or --capture INDEX) and/or --server URL"
        )
    if args.calibration and not args.calibration_ref:
        if not (d / "calibration.json").is_file():
            raise ValueError(f"the snapshot in {d} holds no calibration.json to compare with")
        args.calibration_ref = str(d / "calibration.json")
    if live and not args.ref_image:
        frame = next((d / n for n in ("ref.npy", "ref.png") if (d / n).is_file()), None)
        if frame is None:
            raise ValueError(f"the snapshot in {d} holds no camera frame (ref.npy) to compare with")
        args.ref_image = str(frame)

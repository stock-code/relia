"""relia guard's checks: calibration, camera view, robot inputs and the lerobot-eval command,
each run only when asked for. Bad input raises ValueError; the CLI turns it into exit 2."""

from __future__ import annotations

from relia.checks.calibration import check_file
from relia.checks.camera import grab_frame, read_frame, resize
from relia.checks.robot_check import report_policies


def run_checks(args) -> list[dict]:
    """Each requested pre-run check: {"check", "ok", "lines"}. Bad input raises ValueError."""
    import io
    from contextlib import redirect_stdout

    out = []
    if args.calibration_ref and not args.calibration:
        raise ValueError("--calibration-ref needs --calibration (the current calibration file)")
    if args.calibration:
        lines, ok = check_file(args.calibration, args.calibration_ref, args.tolerance)
        out.append({"check": "calibration", "ok": ok, "lines": lines})
    if args.ref_image:
        from relia.checks.view_check import blank, check_view, compare_view

        if not args.live_image and args.capture is None:
            raise ValueError("--ref-image needs a live frame: --live-image FILE or --capture INDEX")
        try:
            ref = read_frame(args.ref_image)
            if args.live_image:
                live = read_frame(args.live_image)
            else:
                try:
                    live = grab_frame(str(args.capture), (ref.shape[1], ref.shape[0]))
                except ModuleNotFoundError:
                    raise ValueError("--capture needs OpenCV: pip install opencv-python") from None
        except OSError as exc:
            raise ValueError(f"can't read a frame: {exc}") from None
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
        out.append({"check": "view", "ok": not warnings, "lines": lines})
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
    return out


SNAPSHOT = "snapshot.json"
_SNAPSHOT_FILES = ("calibration.json", "ref.npy", "ref.png")


def save_snapshot(args) -> dict:
    """`--save-ref DIR`: keep the calibration and a camera frame as they are now (after
    recording the demos), so later sessions compare with them by `--ref DIR`. lerobot-calibrate
    rewrites its file in place, so the copy is the only record of the recorded calibration."""
    import json
    import shutil
    from datetime import UTC, datetime
    from pathlib import Path

    import numpy as np

    if not (args.calibration or args.live_image or args.capture is not None):
        raise ValueError(
            "--save-ref needs something to keep: --calibration FILE and/or a camera frame "
            "(--live-image FILE or --capture INDEX)"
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
                try:
                    frame = grab_frame(str(args.capture))
                except ModuleNotFoundError:
                    raise ValueError("--capture needs OpenCV: pip install opencv-python") from None
        except OSError as exc:
            raise ValueError(f"can't read a frame: {exc}") from None
        from relia.checks.view_check import BLANK_MEAN, BLANK_STD, _gray

        g = _gray(frame)
        if g.mean() < BLANK_MEAN or g.std() < BLANK_STD:
            raise ValueError(
                f"the frame from {source} looks covered, dark or blank (mean brightness "
                f"{g.mean():.0f} and spread {g.std():.0f} of 255), so nothing was saved: every "
                "later session would be compared with it. Uncover the lens and light the scene "
                "as when recording; if it is uncovered, try another --capture index"
            )
    out.mkdir(parents=True, exist_ok=True)
    for name in _SNAPSHOT_FILES:  # --force: nothing of the old snapshot may outlive it
        (out / name).unlink(missing_ok=True)
    files = []
    meta = {"created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if args.calibration:
        shutil.copyfile(args.calibration, out / "calibration.json")
        files.append("calibration.json")
        meta["calibration_source"] = str(args.calibration)
    if frame is not None:
        np.save(out / "ref.npy", frame)
        files.append("ref.npy")
        try:
            from PIL import Image

            Image.fromarray(frame).save(out / "ref.png")  # to look at; ref.npy is what's read
            files.append("ref.png")
        except ModuleNotFoundError:
            pass
        meta["camera_source"] = str(source)
        meta["frame_shape"] = list(frame.shape)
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
    live = bool(args.live_image) or args.capture is not None
    if not (args.calibration or live):
        raise ValueError(
            "--ref needs something to compare with the snapshot: --calibration FILE (the "
            "current one) and/or a live frame (--live-image FILE or --capture INDEX)"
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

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
        from relia.checks.view_check import check_view, compare_view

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
        lines = [
            *notes,
            f"view: moved {v.dx:+.1%} of the width, {v.dy:+.1%} of the height; tilted "
            f"{v.degrees:+.1f}°; {v.scale:.0%} of the reference size; brightness {v.light:.0%}",
            *(w_.line() for w_ in warnings),
        ]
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

"""relia command line: run, report, compare, gate a change, review failure labels."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from relia.axes import ENVS

DEFAULT_SEVERITIES = (0.25, 0.5, 1.0)


def _cells(axes: list[str], severities: list[float]) -> list[tuple[str, float]]:
    cells = [("baseline", 0.0)]
    cells += [(a, s) for a in axes for s in severities if a != "baseline"]
    return cells


def cmd_run(args) -> int:
    from relia import store
    from relia.axes import AXES
    from relia.run import load, run_cell

    out = Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    rows = out / "episodes.jsonl"
    from relia.axes import axis_name

    try:  # each item one axis or several joined by "+"
        axes = (
            list(AXES) if args.axes == "all" else [axis_name(a) for a in args.axes.split(",") if a]
        )
    except ValueError as e:
        raise SystemExit(f"relia: {e}") from None
    m = load(args.policy, args.env, args.task, args.device)
    m.instruction = args.instruction
    base_seeds = list(range(args.seed, args.seed + args.n))
    stress_seeds = base_seeds[: args.n_stress]
    for axis, sev in _cells(axes, [float(s) for s in args.severities.split(",")]):
        seeds = base_seeds if axis == "baseline" else stress_seeds
        if not seeds:
            continue
        store.append(rows, run_cell(m, axis, sev, seeds, out, args.name, args.batch, args.clips))
    from relia.report import summary_text

    print(f"rows -> {rows}")
    print(summary_text([rows]))
    return 0


def cmd_report(args) -> int:
    from collections import Counter

    from relia.report import load_runs, markdown_card, write_report

    published = {}
    for item in args.published:
        name, _, value = item.partition("=")
        try:
            rate = float(value)
        except ValueError:
            rate = -1.0
        if not name or not 0 <= rate <= 1:
            print(f"relia: --published takes name=rate with a rate from 0 to 1, got {item!r}",
                  file=sys.stderr)  # fmt: skip
            return 2
        published[name] = rate
    files = [Path(r) for r in args.runs]
    try:
        runs, _ = load_runs(files, args.combine)
    except ValueError as e:
        print(f"relia: {e}", file=sys.stderr)
        return 2
    if not runs:
        print(f"relia: no rows in {', '.join(map(str, files))}", file=sys.stderr)
        return 2
    names = Counter((eps[0].run, eps[0].task) for eps in runs.values())
    split = sorted(run for (run, _), n in names.items() if n > 1)
    if split:  # one run's cells in separate files: each would read as its own run
        print(
            f"relia: {', '.join(split)} spans several files, each reported as its own run; "
            "add --combine to read them as one",
            file=sys.stderr,
        )
    if args.markdown:
        card = markdown_card(files, published=published, combine=args.combine)
        if args.out:
            Path(args.out).write_text(card)
            print(f"card -> {args.out}")
        else:
            print(card, end="")
        return 0
    if not args.out:
        print("relia report needs --out <file.html> (or --markdown to print a card)")
        return 2
    path = write_report(
        files, Path(args.out), title=args.title, published=published, combine=args.combine
    )
    print(f"report -> {path}")
    return 0


def cmd_demo(args) -> int:
    from relia.demo import write_demo
    from relia.gate import gate
    from relia.report import summary_text, write_report

    out = Path(args.out)
    if any((out / n / "episodes.jsonl").exists() for n in ("current", "candidate")):
        print(f"relia: {out} already holds demo rows; pick another --out or delete it")
        return 2
    a, b = write_demo(out)
    print(summary_text([a, b]))  # it opens with the made-up-data notice
    from relia import store

    alpha = 0.05
    r = gate(store.read(a), store.read(b), alpha=alpha)
    print(_gate_head(r, "candidate", "current", alpha))
    print(
        "  (the gate checks all cells at once, so its intervals are wider than one comparison "
        "alone, like the summary's head to head)"
    )
    print("\n".join("  " + line for line in r.lines))
    page = write_report([a, b], out / "report.html", title="relia demo report")
    print(f"report -> {page}")
    print(f"Try: relia compare {a.parent} {b.parent} --axis brightness --severity 1; "
          f"relia report {a} {b} --markdown")  # fmt: skip
    return 0


def _share(text: str) -> float:
    v = float(text)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not a share between 0 and 1")
    return v


def _print_json(obj: dict) -> int:
    import json

    print(json.dumps(obj, indent=1))
    return 0


def _compare_json(a, b, args, oa, ob, paired, clusters, v, notes) -> int:
    """compare --json: the verdict and the numbers behind it, as the text prints them."""
    import json

    from relia.setup import differences
    from relia.stats import wilson

    print(json.dumps({
        "run_a": a[0].run, "run_b": b[0].run, "axis": args.axis, "severity": args.severity,
        "paired": paired, "n_a": len(oa), "n_b": len(ob), "k_a": sum(oa), "k_b": sum(ob),
        "rate_a": sum(oa) / len(oa) if oa else None, "rate_b": sum(ob) / len(ob) if ob else None,
        "ci_a": list(wilson(sum(oa), len(oa))), "ci_b": list(wilson(sum(ob), len(ob))),
        "diff": v.diff, "diff_ci": list(v.diff_ci), "verdict": v.decision,
        "p_value": v.p_value, "episodes_needed": v.more_trials, "sentence": v.sentence,
        "pairing": _pairing_note(a, b, args.axis, args.severity, paired, len(oa), clusters),
        "notices": notes, "setup_differs": differences(a, b),
        "sim_to_real": _sim_to_real(a, b, oa, ob, paired),
    }, indent=1))  # fmt: skip
    return 0


def _sim_to_real(a, b, oa, ob, paired: bool) -> dict | None:
    """A paired sim run against an arm run: per placement, where it succeeded. None otherwise
    (made-up rows, a fake-robot rehearsal, or runs that mix places)."""
    from relia.demo import is_synthetic

    envs_a, envs_b = {e.env for e in a}, {e.env for e in b}
    if not paired or envs_a | envs_b != {"sim", "real"} or len(envs_a) != 1:
        return None
    if is_synthetic(a) or is_synthetic(b):
        return None
    sim_ok, real_ok = (oa, ob) if a[0].env == "sim" else (ob, oa)
    both = sum(s and r for s, r in zip(sim_ok, real_ok, strict=True))
    return {"placements": len(oa), "sim": sum(sim_ok), "arm": sum(real_ok), "both": both,
            "only_sim": sum(sim_ok) - both, "only_arm": sum(real_ok) - both}  # fmt: skip


def _pairing_note(a, b, axis, severity, paired: bool, n: int, clusters=None) -> str:
    """How compare matched the two runs' episodes, so a reader knows what the interval is."""
    from relia import store

    key = store.cell_key(axis, severity)
    sa = {e.slot for e in a if e.cell == key}
    sb = {e.slot for e in b if e.cell == key}
    unit = "placements" if any(e.params.get("placement") for e in a) else "seeds"
    if paired:
        note = f"Paired on the {n} {unit} both runs share."
        if clusters and len(set(clusters)) < len(clusters):
            note += (
                f" They replay {len(set(clusters))} starting states (the seed doesn't pick "
                "LIBERO's), so the interval counts starting states, not episodes."
            )
        return note
    shared = len(sa & sb)
    note = (
        f"Not paired: the runs share {shared} of {max(len(sa), len(sb))} {unit}, so this "
        f"compares them as independent samples (wider interval, and the {unit} differ)"
    )
    return note + ("; --shared pairs on the overlap instead." if shared else ".")


def _gate_head(r, candidate: str, current: str, alpha: float) -> str:
    """The gate's first line, the same wherever a gate verdict is printed."""
    head = "PASS" if r.ok else "FAIL"
    return f"{head}: {candidate} vs {current}, {len(r.lines)} cells, family-wise {1 - alpha:.0%}"


def cmd_compare(args) -> int:
    from relia import store
    from relia.report import paired_outcomes, paired_starts
    from relia.setup import differences
    from relia.stats import compare, sequential_paired

    if args.by_task and args.sequential:
        msg = "--by-task and --sequential are separate views: pick one"
        return _json_error(msg) if args.json else _input_error(msg)
    try:
        a, b = store.read(Path(args.a)), store.read(Path(args.b))
    except (OSError, ValueError) as e:
        msg = f"can't read rows: {e}"
        return _json_error(msg) if args.json else _input_error(msg)
    empty = [f for f, rows in ((args.a, a), (args.b, b)) if not rows]
    if empty:
        msg = f"no rows in {', '.join(empty)}"
        return _json_error(msg) if args.json else _input_error(msg)
    from relia.demo import notices

    notes = notices([a, b])
    for note in [] if args.json else notes:
        print(note)
    if args.by_task:
        from relia.report import per_task_verdicts

        rows = per_task_verdicts(a, b)
        an, bn = a[0].run, b[0].run
        if args.json:
            if not rows:
                return _json_error(f"{an} and {bn} share no task at baseline on the same seeds")
            return _print_json({
                "run_a": an, "run_b": bn, "mode": "by_task", "correction": "bonferroni",
                "tasks": [
                    {"task": r.task, "n": r.n, "k_a": r.a_ok, "k_b": r.b_ok,
                     "diff": (r.b_ok - r.a_ok) / r.n, "diff_ci": [r.lo, r.hi], "verdict": r.verdict}
                    for r in rows
                ],
                "notices": notes, "setup_differs": differences(a, b),
            })  # fmt: skip
        print(f"{bn} − {an} by task, intervals for all {len(rows)} tasks at once (Bonferroni):")
        for r in rows:
            v = {"B better": f"{bn} better", "A better": f"{an} better"}.get(r.verdict, r.verdict)
            print(
                f"  {r.task:<24} {r.a_ok:>4}/{r.n:<4} {r.b_ok:>4}/{r.n:<4} "
                f"{r.lo * 100:+4.0f} to {r.hi * 100:+4.0f}  {v}"
            )
        return 0
    key = store.cell_key(args.axis, args.severity)
    missing = [r for r in (a, b) if not any(e.cell == key for e in r)]
    if missing:
        cells = sorted({e.cell for e in a} & {e.cell for e in b})
        where = "baseline" if args.axis == "baseline" else f"{args.axis} {args.severity:g}"
        msg = [f"{missing[0][0].run} has no rows at {where}."]
        if cells:
            opts = ", ".join(
                "no flags" if ax == "baseline" else f"--axis {ax} --severity {sev:g}"
                for ax, sev in cells
            )
            msg.append(f"Both runs have rows at: {opts}.")
        else:
            msg.append("The two runs share no axis and severity.")
        if args.json:
            return _json_error(" ".join(msg))
        print("\n".join(msg))
        return 2
    min_share = 0.0 if args.shared else 0.8
    oa, ob, paired = paired_outcomes(a, b, args.axis, args.severity, min_share)
    clusters = paired_starts(a, b, args.axis, args.severity, min_share) if paired else None
    names = (a[0].run, b[0].run)
    if args.sequential:
        # Pair on the seeds both runs share, in seed order: the order a live run would add them.
        key = store.cell_key(args.axis, args.severity)
        from relia.report import seed_order_pairs

        sa, sb, total = seed_order_pairs(
            [e for e in a if e.cell == key], [e for e in b if e.cell == key]
        )
        if not sa:
            msg = "--sequential needs runs that share seeds in this cell"
            return _json_error(msg) if args.json else _input_error(msg)
        v = sequential_paired(sa, sb, names=names)
        from relia.report import repeat_note

        note = repeat_note(len(sa), total) if len(sa) < total else None
        if args.json:
            return _print_json({
                "run_a": names[0], "run_b": names[1], "mode": "sequential",
                "axis": args.axis, "severity": args.severity,
                "pairs_used": len(sa), "pairs_total": total, "stopped_at": v.stopped_at,
                "e_value": v.e_value, "verdict": v.decision, "sentence": v.sentence,
                "repeat_note": note, "notices": notes, "setup_differs": differences(a, b),
            })  # fmt: skip
        if note:
            print(v.sentence)
            print(note)
            return 0
    else:
        v = compare(oa, ob, paired=paired, names=names, clusters=clusters)
    if args.json:
        return _compare_json(a, b, args, oa, ob, paired, clusters, v, notes)
    print(v.sentence)
    if not args.sequential:
        print(_pairing_note(a, b, args.axis, args.severity, paired, len(oa), clusters))
        # a fake-robot rehearsal is not the arm
        if split := _sim_to_real(a, b, oa, ob, paired):
            print(
                f"Sim-to-real: of {split['placements']} placements, {split['sim']} succeeded in "
                f"sim and {split['arm']} on the arm; {split['both']} in both, "
                f"{split['only_sim']} only in sim, {split['only_arm']} only on the arm."
            )
    diff = differences(a, b)
    if diff:
        print("Setup differs: " + "; ".join(diff))
    return 0


def cmd_race_eval(args) -> int:
    import json
    import shlex

    from relia.race import race
    from relia.race_eval import eval_runner

    out = Path(args.out)
    if _holds_rows(out, (args.name_a, args.name_b)):
        return 2
    try:
        runners = [
            eval_runner(shlex.split(cmd), name, args.env, out / "lerobot-eval", args.policy_type)
            for cmd, name in ((args.a, args.name_a), (args.b, args.name_b))
        ]
    except ValueError as exc:
        print(f"Not started: {exc}")
        return 2
    from relia import preflight

    found = False
    for cmd, name in ((args.a, args.name_a), (args.b, args.name_b)):
        parts = shlex.split(cmd)
        path = preflight.parse(parts).get("policy.path")
        try:
            config = preflight.load_config(path) if path else None
        except (OSError, ValueError):
            config = None  # an unreadable config is lerobot-eval's to report
        try:
            warnings = preflight.preflight(parts, config) if config is not None else []
        except ValueError as exc:  # a flag value lerobot-eval would refuse too
            print(f"Not started: {name}: {exc}")
            return 2
        for w in warnings:
            print(f"{name}: {w.line()[2:]}")
        found = found or bool(warnings)
    if found and args.strict:
        print("Not started (--strict): fix the setup first, or both sides measure the trap.")
        return 2
    seeds = list(range(args.seed, args.seed + args.max))
    names = (args.name_a, args.name_b)
    try:
        v, a, _ = race(*runners, seeds, names=names, out=out, batch=args.chunk, alpha=args.alpha)
    except (RuntimeError, ValueError) as exc:
        print(f"Stopped: {exc}")
        return 1
    print(v.sentence)
    n_tasks = len({e.task for e in a})
    tasks = f"{n_tasks} task{'s' * (n_tasks != 1)}"
    print(f"Ran {len(a)} episodes per policy ({len(a) // max(n_tasks, 1)} seeds x {tasks}).")
    info = {
        "decision": v.decision,
        "episodes_per_policy": len(a),
        "stopped_at": v.stopped_at,
        "e_value": v.e_value,
        "names": names,
        "seeds_from": args.seed,
        "chunk": args.chunk,
    }
    (out / "race.json").write_text(json.dumps(info, indent=2))
    return 0


def _cameras(specs: list[str] | None) -> dict[str, tuple[str, tuple[int, int]]]:
    """--camera NAME=INDEX[:WIDTHxHEIGHT] (default 640x480) -> {name: (index, (w, h))}."""
    out = {}
    for spec in specs or []:
        name, rest = spec.split("=", 1)
        index, _, size = rest.partition(":")
        w, h = (int(v) for v in (size or "640x480").lower().split("x"))
        out[name] = (index, (w, h))
    return out


def _robot_checks(policies: list[str], specs: list[str] | None, rename: str = "") -> bool:
    """Print what check_robot finds for each policy; True when nothing blocks."""
    from relia.preflight import _rename_map, load_config
    from relia.robot_check import check_robot

    cams = {n: wh for n, (_, wh) in _cameras(specs).items()}
    ok = True
    for p in policies:
        blocking, warnings = check_robot(load_config(p), cams, rename=_rename_map(rename))
        status = "blocked" if blocking else ("check" if warnings else "ok")
        print(f"{p}: {status}")
        for w in blocking + warnings:
            print(w.line())
        ok = ok and not blocking
    return ok


def cmd_drift(args) -> int:
    from relia import drift, store
    from relia.demo import notices
    from relia.stats import wilson

    def bad(msg: str) -> int:  # never exit 1: that is an alarm
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    if (args.baseline_rate is None) == (args.baseline is None):
        return bad("give exactly one of --baseline-rate or --baseline")
    if not 0 < args.alpha < 1:
        return bad(f"--alpha must be between 0 and 1, got {args.alpha}")
    try:
        rows = store.read(Path(args.rows))  # in the order they were written: the deployment's
    except (OSError, ValueError) as exc:
        return bad(f"can't read {args.rows}: {exc}")
    try:
        base = store.read(Path(args.baseline)) if args.baseline is not None else None
    except (OSError, ValueError) as exc:
        return bad(f"can't read --baseline {args.baseline}: {exc}")
    if base is not None:
        if not base:
            return bad(f"{args.baseline} has no episodes")
        p0 = drift.baseline_from(sum(e.success for e in base), len(base))
        if not 0 < p0 < 1:
            return bad(
                f"the lower end of {args.baseline}'s 95% interval is {p0:.0%}, so there is no rate "
                "to hold; give --baseline-rate"
            )
    else:
        p0 = args.baseline_rate
        if not 0 < p0 < 1:
            return bad(f"--baseline-rate must be strictly between 0 and 1, got {p0}")
    d = drift.monitor([e.success for e in rows], p0, args.alpha)
    notes = notices([rows]) if rows else []
    code = 1 if d.alarm_at is not None else 0
    if args.json:
        import json

        ci = list(wilson(d.successes, d.n)) if d.n else None
        print(json.dumps({
            "verdict": "alarm" if code else "ok", "exit_code": code, "alarm_at": d.alarm_at,
            "e_value": d.e_value, "threshold": 1 / args.alpha, "baseline": p0, "n": d.n,
            "successes": d.successes, "rate": d.successes / d.n if d.n else None, "ci": ci,
            "sentence": d.sentence, "notices": notes,
        }))  # fmt: skip
        return code
    for note in notes:
        print(note)
    if base is not None:
        print(f"baseline: {p0:.1%}, the lower end of the 95% interval of {len(base)} episodes")
    print(d.sentence)
    return code


def cmd_check_robot(args) -> int:
    return 0 if _robot_checks(args.policy, args.camera, args.rename_map or "") else 1


def _calibration_check(current: str, recorded: str | None, tolerance: float):
    """(lines, ok): against the recorded calibration when given, else the simulator's zeros.
    Unreadable files raise ValueError."""
    from relia.calibration import report, report_diff

    try:
        if recorded:
            return report_diff(Path(current), Path(recorded), tolerance)
        return report(Path(current), tolerance)
    except (OSError, ValueError, AttributeError) as exc:  # JSONDecodeError is a ValueError
        which = f"{current} or {recorded}" if recorded else current
        raise ValueError(f"can't read the calibration {which}: {exc}") from None


def cmd_check_calibration(args) -> int:
    try:
        lines, ok = _calibration_check(args.calibration, args.against, args.tolerance)
    except ValueError as exc:
        print(f"relia: check-calibration: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0 if ok else 1


def _read_frame(path: str):
    """An image file as an RGB uint8 array: .npy with numpy alone, anything else via Pillow."""
    import numpy as np

    if path.lower().endswith(".npy"):
        img = np.load(path, allow_pickle=False)
        if img.ndim == 3 and img.shape[2] == 4:  # RGBA: a camera frame has no alpha
            img = img[..., :3]
    else:
        try:
            from PIL import Image
        except ModuleNotFoundError:
            raise ValueError(
                f"reading {path} needs Pillow (pip install pillow), or save the frame as .npy"
            ) from None
        img = np.asarray(Image.open(path).convert("RGB"))
    if img.ndim not in (2, 3) or img.size == 0:
        raise ValueError(f"{path} is not an image (shape {img.shape})")
    return img


def _resize(img, w: int, h: int):
    """Nearest-neighbour resize with numpy alone (no Pillow or OpenCV needed)."""
    import numpy as np

    rows = (np.arange(h) * img.shape[0] / h).astype(int)
    cols = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[rows][:, cols]


def _guard_checks(args) -> list[dict]:
    """Each requested pre-run check: {"check", "ok", "lines"}. Bad input raises ValueError."""
    import io
    from contextlib import redirect_stdout

    out = []
    if args.calibration_ref and not args.calibration:
        raise ValueError("--calibration-ref needs --calibration (the current calibration file)")
    if args.calibration:
        lines, ok = _calibration_check(args.calibration, args.calibration_ref, args.tolerance)
        out.append({"check": "calibration", "ok": ok, "lines": lines})
    if args.ref_image:
        from relia.view_check import check_view, compare_view

        if not args.live_image and args.capture is None:
            raise ValueError("--ref-image needs a live frame: --live-image FILE or --capture INDEX")
        try:
            ref = _read_frame(args.ref_image)
            if args.live_image:
                live = _read_frame(args.live_image)
            else:
                try:
                    live = _grab_frame(str(args.capture), (ref.shape[1], ref.shape[0]))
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
            live = _resize(live, w, h)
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
                ok = _robot_checks(args.policy, args.camera, args.rename_map or "")
        except (OSError, ValueError) as exc:
            raise ValueError(f"can't read --policy: {exc}") from None
        out.append({"check": "robot", "ok": ok, "lines": buf.getvalue().splitlines()})
    if args.eval_cmd:
        import shlex

        from relia.preflight import load_config, parse, preflight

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


def cmd_guard(args) -> int:
    """Run the requested pre-run checks; start the command only when they all pass (or --force).
    Exit: the command's own code when it runs; 1 when a check blocks it; 2 for bad input."""
    import json
    import subprocess

    command = list(args.command or [])
    if command[:1] == ["--"]:
        command = command[1:]

    def bad(msg: str) -> int:
        if args.json:
            return _json_error(msg)
        print(f"relia: guard: {msg}", file=sys.stderr)
        return 2

    if not (args.calibration or args.ref_image or args.policy or args.eval_cmd):
        return bad("give at least one check: --calibration, --ref-image, --policy or --eval-cmd")
    try:
        checks = _guard_checks(args)
    except ValueError as exc:
        return bad(str(exc))
    failed = [c["check"] for c in checks if not c["ok"]]
    blocked = bool(failed) and not args.force
    if args.json and (blocked or not command):
        code = 1 if failed else 0
        verdict = "blocked" if failed else "ok"
        print(json.dumps({"verdict": verdict, "exit_code": code, "failed": failed,
                          "command": command, "checks": checks}))  # fmt: skip
        return code
    for c in checks:
        print(f"{c['check']}: {'ok' if c['ok'] else 'FAILED'}")
        for line in c["lines"]:
            print(f"  {line}")
    if blocked:
        what = " ".join(command) if command else "nothing to start"
        print(f"guard: {', '.join(failed)} failed; not started: {what} (fix it, or --force)")
        return 1
    if failed:
        print(f"guard: {', '.join(failed)} failed; starting anyway because of --force")
    if not command:
        return 1 if failed else 0
    sys.stdout.flush()
    try:
        return subprocess.run(command).returncode
    except OSError as exc:
        return bad(f"could not start {command[0]}: {exc}")


def cmd_check_pose(args) -> int:
    import json

    import numpy as np
    from PIL import Image

    from relia import pose
    from relia.so101_sim import SO101Sim

    sim = SO101Sim(size=(60, 80))
    steps = pose.poses(args.step)
    low = min(steps, key=lambda p: sim.tip_height(p.goal))
    if sim.tip_height(low.goal) < 0.05:
        raise SystemExit(f"relia: pose '{low.name}' brings the gripper within 5 cm of the table "
                         f"in the simulator; use a smaller --step")  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    middle = sim.picture(pose.MIDDLE)

    def picture(p: pose.Pose, i: int) -> str:
        img = middle if p.name == "middle" else np.concatenate([middle, sim.picture(p.goal)], 1)
        path = out / f"{i + 1:02d}-{p.name}.png"
        Image.fromarray(img).save(path)
        return str(path) + ("" if p.name == "middle" else "  (left: middle, right: this pose)")

    if args.robot == "so101-sim":
        robot = SO101Sim(size=(60, 80))
        robot.start_episode(placement={"x_mm": 2000.0})
        robot.max_s = 1e9
        ask = lambda _q: "y"  # noqa: E731
    else:
        from lerobot.robots import make_robot_from_config
        from lerobot.robots.so_follower import SO101FollowerConfig

        if not args.port:
            raise SystemExit("relia: --robot so101 needs --port (find it with lerobot-find-port)")
        robot = make_robot_from_config(
            SO101FollowerConfig(port=args.port, id=args.robot_id, max_relative_target=5.0)
        )
        print("The arm will move one joint at a time, slowly. Keep the space around it clear and "
              "a hand on its power switch.")  # fmt: skip
        if input("Enter to start, q to quit: ").strip().lower().startswith("q"):
            return 1
        robot.connect()
        ask = input
    try:
        results = pose.check(robot, steps, picture, ask, print, args.seconds)
    finally:
        robot.disconnect()
    ok, lines = pose.verdict(results, args.tolerance)
    (out / "check-pose.json").write_text(
        json.dumps(
            {"robot": args.robot, "robot_id": args.robot_id, "ok": ok, "results": results}, indent=1
        )
    )
    print(
        "\n"
        + (
            "Pose check passed: every joint moved as the simulator does. Next: relia "
            "replay-scripted."
            if ok
            else "Pose check failed:\n- " + "\n- ".join(lines)
        )
    )
    return 0 if ok else 1


def cmd_check_eval(args) -> int:
    import json
    import shlex

    from relia.preflight import load_config, parse, preflight

    def bad(msg: str) -> int:
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    try:
        cmd = shlex.split(args.cmd)
    except ValueError as exc:  # an unmatched quote
        return bad(f"check-eval could not split the command ({exc}): check its quotes")
    flags = parse(cmd)
    path = flags.get("policy.path") or flags.get("model.repo_or_path")  # eval, or policy-server
    if not path:
        return bad(
            "check-eval needs the command's --policy.path (or a policy server's "
            "--model.repo_or_path) to read the checkpoint's config"
        )
    try:
        config = load_config(path)
    except (OSError, ValueError) as exc:
        return bad(f"Could not read {path}/config.json: {exc}")
    try:
        warnings = preflight(cmd, config)
    except ValueError as exc:  # a flag value lerobot-eval would refuse too
        return bad(f"check-eval: {exc}")
    code = 1 if warnings and args.strict else 0
    if args.json:
        print(json.dumps({
            "verdict": "warnings" if warnings else "ok", "exit_code": code, "policy": path,
            "warnings": [{"issue": w.issue, "text": w.text, "line": w.line()} for w in warnings],
        }))  # fmt: skip
        return code
    if not warnings:
        print(
            "No known traps found in this command (checked: lerobot #5373, #5185, #4578, "
            "#4614, #5118, #5375, #5525, X-VLA control mode, LIBERO starting states)."
        )
        return 0
    print(f"{len(warnings)} thing{'s' * (len(warnings) != 1)} to fix before this run counts:")
    print("\n".join(w.line() for w in warnings))
    return code


def cmd_import(args) -> int:
    from relia import store
    from relia.importer import import_eval

    out = Path(args.out) / "episodes.jsonl"
    if out.exists() and not args.append:
        print(f"{out} already has rows; pick a new --out, or --append another chunk")
        return 2
    from relia.importer import import_inspect_robots, is_inspect_robots_log

    if Path(args.path).suffix.lower() == ".csv":
        source = "csv"
    elif is_inspect_robots_log(Path(args.path)):
        source = "inspect-robots"
    else:
        source = "lerobot-eval"
    if source == "lerobot-eval" and not (args.policy and args.env):
        print("Not imported: lerobot-eval output needs --policy and --env")
        return 2
    try:
        if source == "csv":
            from relia.importer import import_csv

            eps = import_csv(
                Path(args.path),
                args.name,
                args.policy or "",
                args.env or "csv",
                args.task or "task",
            )
        elif source == "inspect-robots":
            eps = import_inspect_robots(Path(args.path), args.name, args.scorer, args.threshold)
        else:
            eps = import_eval(
                Path(args.path),
                args.name,
                args.policy,
                args.env,
                args.seed,
                args.task,
                args.policy_type,
            )
    except (OSError, ValueError) as exc:
        print(f"Not imported: {exc}")
        return 2
    if out.exists():
        have = {(e.task, e.seed, e.cell) for e in store.read(out)}  # another cell may reuse seeds
        repeats = [e for e in eps if (e.task, e.seed, e.cell) in have]
        if repeats:
            r = repeats[0]
            print(
                f"Not imported: {len(repeats)} episodes are already in {out} "
                f"(first: {r.task} seed {r.seed}, {r.axis} {r.severity:g}); was --seed right?"
            )
            return 2
    store.append(out, eps)
    tasks = sorted({e.task for e in eps})
    ok = sum(e.success for e in eps)
    print(
        f"Imported {len(eps)} episodes from {len(tasks)} task{'s' * (len(tasks) != 1)} "
        f"({ok} succeeded) to {out}"
    )
    gym_ids = sorted(
        {
            e.task
            for e in eps
            if (e.setup or {}).get("instruction") in (e.task, e.task.split(":")[0])
        }
    )
    if gym_ids:
        print(
            "Warning: the policy was given the task id as its instruction on "
            + ", ".join(gym_ids)
            + "; a language-conditioned policy's score would be meaningless (lerobot #5373)"
        )
    if source == "inspect-robots":
        print(
            f"From inspect-robots: trials pair by scene and epoch; failures carry the stated "
            f"termination reason; success is {eps[0].setup['scorer']} >= {args.threshold:g}."
            if eps
            else "From inspect-robots: no scored trials."
        )
    elif source == "csv":
        print(
            "From CSV: rows pair with another run by (task, seed); failure labels and stress "
            "cells are only as given in the file."
        )
    else:
        print("Imported rows have no reward trace: failures stay unlabelled, no stress curves.")
    return 0


def cmd_relabel(args) -> int:
    from relia import store
    from relia.taxonomy import classify, rule_task

    for run in args.runs:
        path = Path(run)
        eps = store.read(path)
        changed = 0
        for e in eps:
            new = classify(rule_task(e), e.rewards, e.success, e.contact_hold, e.moved_mm)
            changed += new != e.label
            e.label = new
        if changed and not args.dry_run:
            store.write(path, eps)
        verb = "would change" if args.dry_run else "changed"
        print(f"{path}: {verb} {changed} of {len(eps)} labels")
    return 0


def cmd_rank(args) -> int:
    from relia import store
    from relia.demo import notices
    from relia.rank import from_csv, from_episodes, rank

    def bad(msg: str) -> int:
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    trials, skipped, runs = [], 0, []
    for path in map(Path, args.rows):
        try:
            if path.suffix == ".csv":
                if not args.policy_col or not args.score_col:
                    return bad(f"{path}: a CSV needs --policy-col and --score-col")
                t, s = from_csv(
                    path, args.policy_col, args.score_col, args.group_col, args.slot_col
                )
                trials, skipped = trials + t, skipped + s
            else:
                runs.append(store.read(path))
                trials += from_episodes(runs[-1])
        except (OSError, ValueError, KeyError) as exc:
            return bad(f"{path}: can't read it ({exc})")
    if len({t.policy for t in trials}) < 2:
        return bad("rank needs 2 or more policies")
    r = rank(trials, seed=args.seed)
    if args.json:
        import json

        seps = [p.separated for p in r.rows[:-1]]
        print(json.dumps({
            "rows": [{"rank": i, "policy": p.policy, "n": p.n, "mean": p.mean, "ci": list(p.ci),
                      "rank_range": list(p.rank_range), "separated": p.separated,
                      "gap_ci": list(p.gap_ci) if p.gap_ci else None}
                     for i, p in enumerate(r.rows, 1)],
            "clearly_ahead": sum(seps), "total_pairs": len(seps), "paired": r.paired,
            "same_groups": r.same_groups, "skipped": skipped, "notices": notices(runs),
        }))  # fmt: skip
        return 0
    width = max(len(p.policy) for p in r.rows)
    for note in notices(runs):
        print(note)
    print(
        f"{'rank':<5} {'policy':<{width}} {'n':>5}  "
        "mean   95% interval  rank could be  ahead of next"
    )
    for i, p in enumerate(r.rows, 1):
        lo, hi = p.rank_range
        ahead = "" if p.separated is None else ("yes" if p.separated else "no")
        if p.gap_ci:
            ahead += f" ({p.gap_ci[0]:+.2f} to {p.gap_ci[1]:+.2f})"
        print(
            f"{i:<5} {p.policy:<{width}} {p.n:>5}  {p.mean:.2f}   {p.ci[0]:.2f} to {p.ci[1]:.2f}"
            f"  {lo if lo == hi else f'{lo}-{hi}':<13}  {ahead}"
        )
    seps = [p.separated for p in r.rows[:-1]]
    print(
        f"Clearly ahead of the next one: {sum(seps)} of {len(seps)} (each pair at 95% on its own)."
    )
    print(
        "Resampled by shared slots (paired)."
        if r.paired
        else "Trials resampled per policy within each task; assumes they are independent "
        "(rig or day effects would widen these)."
    )
    if not r.same_groups:
        print("Policies ran different tasks: their means are not comparable.")
    if skipped:
        print(f"Skipped {skipped} rows with no score.")
    return 0


def cmd_gate(args) -> int:
    try:
        return _gate(args)
    except Exception as e:  # exit 1 means a measured regression; a crash must not look like one
        msg = f"gate could not run: {type(e).__name__}: {e}"
        if getattr(args, "json", False):
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2


def _input_error(msg: str) -> int:
    """Bad input: one line on stderr, exit 2 (never 1: that's a verdict)."""
    print(f"relia: {msg}", file=sys.stderr)
    return 2


# Optional extras: a missing one is an install step, not a crash.
SIM_MODULES = {
    "lerobot", "torch", "torchvision", "mujoco", "gymnasium", "gym_aloha", "gym_pusht",
    "cv2", "PIL", "av", "datasets", "huggingface_hub", "feetech_servo_sdk", "scservo_sdk",
}  # fmt: skip


def _missing_extra(name: str) -> str:
    msg = (
        f"this command needs the simulator extra ({name} is not installed): "
        'pip install "relia-robotics[sim]", or uv sync --extra sim from a checkout'
    )
    if sys.version_info >= (3, 14):
        msg += "; the simulators need Python 3.12 or 3.13 (lerobot 0.7.0 pins numpy below 2.3)"
    return msg


def _json_error(msg: str) -> int:
    """--json: bad input or a crash, as JSON on stdout with exit 2 (never 1: that's a verdict)."""
    import json

    print(json.dumps({"verdict": "error", "exit_code": 2, "error": msg}))
    return 2


def _gate(args) -> int:
    from relia.gate import gate
    from relia.setup import differences

    sides = _gate_sides(args)
    if not 0 < args.alpha < 1:
        sides = f"--alpha is a false-fail rate between 0 and 1, got {args.alpha:g}"
    if isinstance(sides, str):
        if args.json:
            return _json_error(sides)
        print(f"relia: {sides}", file=sys.stderr)
        return 2
    main_eps, cand = sides
    r = gate(main_eps, cand, alpha=args.alpha)
    if not r.cells:  # nothing measured (no shared cell): bad input, never a regression
        if args.json:
            return _json_error(r.lines[0])
        print(f"relia: {r.lines[0]}", file=sys.stderr)
        return 2
    from relia.demo import notices

    if args.json:
        return _gate_json(r, main_eps, cand, args.alpha, notices([main_eps, cand]))
    for note in notices([main_eps, cand]):  # before the verdict, so a pasted PASS can't hide it
        print(note)
    print(_gate_head(r, cand[0].run, main_eps[0].run, args.alpha))
    print("\n".join("  " + line for line in r.lines))
    # Rows reproduce per setup, not across machines: the verdict may measure both.
    unrecorded = [e[0].run for e in (main_eps, cand) if any(not x.setup for x in e)]
    diff = [] if unrecorded else differences(main_eps, cand)
    if unrecorded:
        print(f"Setup not recorded for {', '.join(unrecorded)}: can't check both used one setup")
    elif diff:
        print("Setup differs: " + "; ".join(diff))
        print("  the gap may come from the setup as well as the policy; rerun both on one setup")
    return 0 if r.ok else 1


def _gate_json(r, main_eps, cand, alpha: float, notes: list[str]) -> int:
    import json

    from relia.setup import differences

    unrecorded = [e[0].run for e in (main_eps, cand) if any(not x.setup for x in e)]
    rc = 0 if r.ok else 1
    print(json.dumps({
        "verdict": "pass" if r.ok else "fail", "exit_code": rc,
        "main": main_eps[0].run, "candidate": cand[0].run, "alpha": alpha,
        "headline": _gate_head(r, cand[0].run, main_eps[0].run, alpha),
        "cells": r.cells, "lines": r.lines, "notices": notes,
        "setup_unrecorded": unrecorded,
        "setup_differs": [] if unrecorded else differences(main_eps, cand),
    }, indent=1))  # fmt: skip
    return rc


def _gate_sides(args):
    """Each side's rows, or why they can't be gated. Two paths, or `--main`/`--candidate` with one
    file per stress cell: each side's files must hold one run, and no cell and seed twice."""
    from relia.report import load_runs

    flags = args.main_files or args.candidate_files
    if flags and (args.main or args.candidate):
        return "give the two runs either as two paths or with --main and --candidate, not both"
    if flags and not (args.main_files and args.candidate_files):
        return "--main and --candidate both need at least one file"
    if not flags and not (args.main and args.candidate):
        return "gate needs the current and the candidate run"
    picked = []
    for name, files in (
        ("main", args.main_files or [args.main]),
        ("candidate", args.candidate_files or [args.candidate]),
    ):
        # a typo, or a folder whose rows were never written, is bad input, not a regression
        missing = [
            f
            for f in files
            if not (Path(f) / "episodes.jsonl" if Path(f).is_dir() else Path(f)).exists()
        ]
        if missing:
            return (
                f"no rows at {', '.join(missing)} ({name}): "
                "no such file, or a folder with no episodes.jsonl"
            )
        try:
            runs, _ = load_runs([Path(f) for f in files], combine=True)
        except ValueError as e:
            return str(e)
        if not runs:
            return f"no rows in the {name} files"
        if len(runs) > 1:
            names = ", ".join(sorted({eps[0].run for eps in runs.values()}))
            return f"the {name} files hold more than one run ({names}); gate one run per side"
        picked.append(next(iter(runs.values())))
    return picked[0], picked[1]


def cmd_race_real(args) -> int:
    import random

    from relia import real

    w, h = (float(v) for v in args.workspace.lower().split("x"))
    y0, y1 = (float(v) for v in args.yaw.split("-"))
    ws = real.Workspace((0.0, w), (0.0, h), (y0, y1), args.snap_mm, args.snap_deg)
    if args.sheet:
        Path(args.sheet).write_text(real.sheet_html(ws, args.task))
        print(f"placement sheet -> {args.sheet} (print at 100%, check the 100 mm bar)")
        return 0
    pairs = real.schedule(args.seed, args.max, ws)
    names = (args.name_a, args.name_b)
    if (args.demos or args.demos_b) and args.robot not in ("so101", "so101-sim"):
        raise SystemExit(
            "relia: --demos is the SO-101's training dataset; "
            "use it with --robot so101 or so101-sim"
        )
    # before anything connects or moves: the cameras against training (a real arm only)
    view = _view_preflight(args) if args.demos and args.robot == "so101" else {}
    if args.demos and args.robot == "so101" and not _prompt_preflight(args) and not args.force:
        raise SystemExit("relia: fix the prompt before the arm moves (see above), or pass --force")
    if args.robot == "fake":
        pa, pb = (float(v) for v in args.fake.split(","))
        robot = real.FakeRobot({args.a: pa, args.b: pb}, random.Random(args.seed))
        operator = real.AutoOperator()
    else:
        robot = _lerobot_robot(args)
        operator = (
            real.AutoOperator("sim")
            if args.robot in ("sim", "so101-sim")
            else real.TerminalOperator(args.operator, args.task, args.max)
        )
    out = Path(args.out)
    from relia import setup

    device = "none" if args.robot == "fake" else setup.pick_device(args.device)
    made_by = setup.collect(device, 1, args.instruction) | {"robot": args.robot}
    made_by["policy_seed"] = real.SEEDING["policy_seed"]
    if args.robot == "so101-sim":  # what `relia verify` needs to rerun these rows
        made_by |= {"sim_size": args.sim_size, "max_s": args.max_s, "fps": args.fps}
    if args.robot == "so101":  # each arm has its own calibration
        made_by["robot_id"] = args.robot_id
    if args.demos:  # which training demos each side's commands were measured against
        made_by["envelope_demos"] = {
            args.name_a: args.demos,
            args.name_b: args.demos_b or args.demos,
        }
    if view:  # how the cameras sat against training, this session
        made_by["view"] = view
    try:  # Ctrl-C stops a session: the arm still goes back to rest before it is let go
        v, *_ = real.race_real(
            robot, operator, (args.a, args.b), names, args.task, pairs, out, args.alpha,
            on_pair=real.progress(names, args.alpha, args.blind), blind=args.blind,
            made_by=made_by,
        )  # fmt: skip
    finally:
        if hasattr(robot, "disconnect"):
            robot.disconnect()
    print(v.sentence)
    print(f"rows -> {out / args.name_a}/episodes.jsonl, {out / args.name_b}/episodes.jsonl")
    return 0


def _lerobot_robot(args):
    """A lerobot robot driven by relia: lerobot's SimRobot (the simulator reports success) or a
    real SO-101 follower on a serial port (a person marks success)."""
    from relia.lerobot_robot import LerobotRobot

    if args.robot == "so101" and not args.port:
        raise SystemExit("relia: --robot so101 needs --port (find it with lerobot-find-port)")
    if (
        args.robot == "so101"
        and not _robot_checks([args.a, args.b], args.camera)
        and not args.force
    ):
        raise SystemExit("relia: fix the above before the arm moves, or pass --force")
    if args.robot == "so101-sim":
        from relia.so101_sim import SO101Sim

        w, h = (int(v) for v in args.sim_size.lower().split("x"))
        sim = SO101Sim(fps=args.fps, max_s=args.max_s, size=(h, w))
        return LerobotRobot(sim, [args.a, args.b], args.instruction or args.task, args.fps,
                            args.max_s, args.device, realtime=False, seed=args.seed,
                            bounds=_side_bounds(args))  # fmt: skip
    if args.robot == "sim":
        from lerobot.envs import configs as env_configs
        from lerobot.robots.sim_robot import SimRobotConfig

        env_cls = getattr(env_configs, ENVS[args.sim_env].config)
        cfg = SimRobotConfig(env=env_cls(task=args.sim_task))
        return LerobotRobot(cfg, [args.a, args.b], args.instruction or "", args.fps, args.max_s,
                            args.device, realtime=False, seed=args.seed)  # fmt: skip
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101FollowerConfig

    cams = {}
    for name, (index, (w, h)) in _cameras(args.camera).items():
        source = int(index) if index.isdigit() else Path(index)
        # lerobot's default 1 s warm-up times out on USB cameras ("Timed out waiting for frame")
        cams[name] = OpenCVCameraConfig(source, fps=args.fps, width=w, height=h, warmup_s=3)
    cfg = SO101FollowerConfig(port=args.port, id=args.robot_id, cameras=cams)
    starts = _start_limits(args)
    return LerobotRobot(cfg, [args.a, args.b], args.instruction or args.task, args.fps,
                        args.max_s, args.device, bounds=_side_bounds(args),
                        start_limits=starts, force=args.force)  # fmt: skip


def _holds_rows(out: Path, names) -> bool:
    """True (and says so) when a run would append to rows already in --out: rerunning into the
    same folder would count those seeds twice in compare, gate and report."""
    held = [n for n in names if (out / n / "episodes.jsonl").exists()]
    if held:
        print(f"{out} already holds rows for {', '.join(held)}; pick a new --out")
    return bool(held)


def _axis_spec(spec: str) -> str:
    """--axis: one stress axis or several joined by "+", stored under one name."""
    import argparse

    from relia.axes import axis_name

    try:
        return axis_name(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _compare_axis(spec: str) -> str:
    """compare --axis: relia's own axes in their stored order, or any other name as written
    (imported CSV rows keep their own axis names, e.g. lighting)."""
    import argparse

    from relia.axes import axis_name

    spec = spec.strip()
    if not spec:
        raise argparse.ArgumentTypeError("--axis needs a name")
    try:
        return axis_name(spec)
    except ValueError:
        return spec


def cmd_pick(args) -> int:
    from relia.pick import clean_only_note, pick
    from relia.run import load, run_cell

    if args.axis == "baseline":
        args.severity = 0.0  # baseline rows are one cell, whatever --severity says
    if not 0 <= args.severity <= 1:
        raise SystemExit("relia: --severity runs from 0 to 1")
    out = Path(args.out)
    names = args.name or [p.rstrip("/").split("/")[-1] for p in args.policy]
    if len(names) != len(args.policy) or len(set(names)) != len(names):
        raise SystemExit("relia: give one distinct --name per --policy (or none)")
    if _holds_rows(out, names):
        return 2
    bot = None
    if args.env == "so101-sim":
        runners, bot = _so101_sim_runners(args, names)
        seeds = list(range(args.max))  # pair indexes into race-real's placement schedule
    else:
        runners = {}
        for policy, name in zip(args.policy, names, strict=True):
            (out / name / "clips").mkdir(parents=True, exist_ok=True)
            m = load(policy, args.env, args.task, args.device)

            def run(seeds, m=m, name=name):
                return run_cell(m, args.axis, args.severity, seeds, out / name, name, args.batch,
                                clips=args.clips or "failures")  # fmt: skip

            runners[name] = run
        seeds = list(range(args.seed, args.seed + args.max))
    try:
        r = pick(runners, seeds, out, batch=args.batch, alpha=args.alpha)
    finally:
        if bot is not None:
            bot.disconnect()
    print(r.sentence)
    note = clean_only_note(args.axis, r.survivors)
    if note:
        print(note)
    return 0


def _so101_sim_runners(args, names):
    """Checkpoints on the simulated SO-101, on race-real's placement schedule for `--seed`, so
    a checkpoint picked here is raced on the same placements later (and on the arm)."""
    from relia import real, setup
    from relia.clips import wanted
    from relia.lerobot_robot import LerobotRobot
    from relia.perturb import StressedRobot
    from relia.so101_sim import SO101Sim

    w, h = (int(v) for v in args.sim_size.lower().split("x"))
    sim = StressedRobot(SO101Sim(max_s=args.max_s, size=(h, w)), args.axis, args.severity)
    clips = getattr(args, "clips", None) or "none"
    bot = LerobotRobot(sim, args.policy, args.task, max_s=args.max_s, device=args.device,
                       realtime=False, seed=args.seed, keep_frames=clips != "none")  # fmt: skip
    pairs = real.schedule(args.seed, args.max, real.Workspace())
    made_by = setup.collect(setup.pick_device(args.device), 1) | real.SEEDING | {
        "robot": "so101-sim", "sim_size": args.sim_size, "max_s": args.max_s, "fps": sim.fps,
    }  # fmt: skip

    def runner(policy, name):
        def run(idx):
            rows = []
            for i in idx:
                r = bot.run(policy, pairs[i])
                row = real._row(name, policy, args.task, pairs[i], r, bool(r.truth), "sim", 0,
                                made_by=made_by, axis=args.axis, severity=args.severity,
                                stress=sim.params)  # fmt: skip
                if r.recorder is not None and wanted(clips, row.success):
                    from lerobot.utils.io_utils import write_video

                    row.clip = r.recorder.save(Path(args.out) / name, args.axis, args.severity,
                                               i, fps=sim.fps, write=write_video)  # fmt: skip
                rows.append(row)
            return rows

        return run

    return {n: runner(p, n) for p, n in zip(args.policy, names, strict=True)}, bot


def cmd_replay_scripted(args) -> int:
    from relia import pose, real, setup
    from relia.scripted import Replay, replay
    from relia.so101_sim import SO101Sim

    sim = SO101Sim(fps=args.fps, max_s=args.max_s, size=(60, 80))  # plans only; nothing renders
    robot, rest = None, None
    if args.robot == "so101":
        from lerobot.robots import make_robot_from_config
        from lerobot.robots.so_follower import SO101FollowerConfig

        if not args.port:
            raise SystemExit("relia: --robot so101 needs --port (find it with lerobot-find-port)")
        robot = make_robot_from_config(SO101FollowerConfig(port=args.port, id=args.robot_id))
        robot.connect()
        try:
            rest = pose.reading(robot)
        except Exception:
            robot.disconnect()
            raise
    operator = (
        real.AutoOperator("sim")
        if robot is None
        else real.TerminalOperator(args.operator, args.task, args.max)
    )
    made_by = setup.collect("cpu", 1) | {"robot": args.robot, "fps": args.fps, "max_s": args.max_s}
    if robot is not None:
        made_by["robot_id"] = args.robot_id
    pairs = real.schedule(args.seed, args.max, real.Workspace())
    try:
        runner = Replay(sim, robot, args.fps, rest=rest)
        rows = replay(runner, operator, args.task, pairs, Path(args.out), made_by)
    finally:
        if robot is not None:
            pose.park(robot, rest, print)
            robot.disconnect()
    ok = sum(r.success for r in rows)
    print(f"scripted pick on {args.robot}: lifted {ok} of {len(rows)} placements -> {args.out}")
    if robot is not None:
        print(f"Compare with the simulator: relia replay-scripted --robot so101-sim --seed "
              f"{args.seed} --max {args.max} --out <sim dir>, then relia compare.")  # fmt: skip
    return 0


def _open_dataset(LeRobotDataset, args):
    """A local LeRobot folder (named by --repo-id), or a Hugging Face Hub repo id like
    owner/name (downloaded into the Hub cache)."""
    if Path(args.root).exists():
        _refuse_old_format(args.root, args.repo_id)
        return LeRobotDataset(args.repo_id, root=args.root)
    if args.root.count("/") == 1 and all(args.root.split("/")):
        print(
            f"relia: no folder {args.root}; opening it from the Hugging Face Hub", file=sys.stderr
        )
        return LeRobotDataset(args.root)
    raise SystemExit(f"relia: {args.root} is neither a folder nor a Hub dataset id (owner/name)")


def _refuse_old_format(root: str, repo_id: str | None) -> None:
    """Stop before lerobot opens a local folder in a LeRobot format older than v3.0: lerobot's
    own refusal is a page of text for v2.1 and a NotImplementedError for anything older."""
    import json
    import shlex

    try:
        version = json.loads((Path(root) / "meta/info.json").read_text())["codebase_version"]
        major = int(str(version).lstrip("v").split(".")[0])
    except (OSError, ValueError, KeyError, TypeError):
        return  # no readable version: lerobot decides
    if major >= 3:
        return
    msg = f"relia: {root}: a LeRobot {version} dataset; the installed lerobot reads v3.0"
    if str(version).lstrip("v").startswith("2.1"):
        named = repo_id if repo_id and repo_id != "local/dataset" else "<owner/name>"  # the default
        msg += (
            "; convert it with: python -m lerobot.scripts.convert_dataset_v21_to_v30 "
            f"--repo-id={named} --root={shlex.quote(root)} "
            "--push-to-hub=false"
        )
    else:
        msg += "; lerobot converts to v3.0 from v2.1 only"
    raise SystemExit(msg)


def _is_format_error(e: BaseException) -> bool:
    """lerobot's refusal of a dataset format it can't read (its CompatibilityError), matched by
    name so that core code needs no lerobot import."""
    return any(c.__name__ == "CompatibilityError" for c in type(e).__mro__)


def _format_error_text(e: BaseException) -> str:
    """lerobot's multi-paragraph refusal as one line: the format and the command that converts it
    (Hub datasets; a local folder is refused earlier by _refuse_old_format)."""
    lines = [x.strip() for x in str(e).splitlines()]
    said = next((x for x in lines if x and not x.startswith("```")), "")
    command = next((x for x in lines if x.startswith("python -m ")), "")
    text = "the installed lerobot can't read this dataset's format"
    text += f" ({said.rstrip('.')})" if said else ""
    return text + (f"; convert it with: {command}" if command else "")


def _camera_key(ds, camera: str | None) -> str:
    """The dataset feature for --camera; with none named, "front", else the only camera."""
    cams = [k.split(".")[-1] for k in ds.meta.features if k.startswith("observation.images.")]
    if camera is None:
        camera = "front" if "front" in cams or len(cams) != 1 else cams[0]
    if camera not in cams:
        raise SystemExit(
            f"relia: no camera '{camera}' in this dataset; pick one with --camera: {cams}"
        )
    return f"observation.images.{camera}"


def _checked_demos(LeRobotDataset, args):
    """The dataset's camera key and its demo check."""
    import numpy as np

    from relia.demos import Demo, action_names, check

    ds = _open_dataset(LeRobotDataset, args)
    key = _camera_key(ds, args.camera)
    actions = np.asarray(ds.hf_dataset["action"], dtype=np.float32)
    demos = []
    for e in range(ds.meta.total_episodes):
        lo, hi = ds.meta.episodes[e]["dataset_from_index"], ds.meta.episodes[e]["dataset_to_index"]
        demos.append(Demo(ds[lo][key].numpy(), actions[lo:hi]))
    names = action_names(ds.meta.features["action"].get("names"), actions.shape[1])
    return key, check(demos, names)


def _check_demo_stats(args, bad_input) -> int:
    """--stats-only: meta/info.json and meta/stats.json only; no lerobot, no torch."""
    import json

    from relia import dataset_stats

    if args.compare:
        return bad_input("--stats-only checks one dataset; drop --compare")
    try:
        info, stats = dataset_stats.load(args.root)
        found = dataset_stats.audit(info, stats)
    except ValueError as exc:
        return bad_input(str(exc))
    except OSError as exc:  # the Hub: offline, a 404 for a private or missing dataset
        return bad_input(f"{args.root}: could not fetch its metadata: {exc}")
    code = 1 if found else 0
    if args.json:
        print(json.dumps({"dataset": args.root, "verdict": "traps" if found else "ok",
                          "exit_code": code, "findings": found}, indent=2))  # fmt: skip
        return code
    print(dataset_stats.sentence(found))
    for f in found:
        print(f"- {f['text']}")
    return code


def cmd_check_demos(args) -> int:
    import contextlib
    import json

    def bad_input(msg: str) -> int:  # exit 2, never 1: 1 means contradictory demos
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    def why(e: BaseException, root: str) -> str:
        if isinstance(e, KeyError):
            return f"{root}: no {e} in this dataset"
        if _is_format_error(e):
            return f"{root}: {_format_error_text(e)}"
        msg = str(e).removeprefix("relia: ")
        return msg if msg.startswith((f"{root} ", f"{root}:")) else f"{root}: {msg}"

    if args.stats_only:
        return _check_demo_stats(args, bad_input)
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return bad_input(
            "check-demos reads LeRobot datasets: "
            + _missing_extra("lerobot")
            + f"; without it, relia check-demos {args.root} --stats-only still checks the "
            "dataset's metadata (near-zero std, missing stats)"
        )

    from relia.demos import EPISODES_NOTE, changes, compare, joint_table, range_shifts, to_dict

    def checked(a):  # with --json, whatever a library prints goes to stderr, not into the JSON
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            return _checked_demos(LeRobotDataset, a)

    bad = (ValueError, OSError, KeyError, SystemExit)  # a bad path, camera or dataset
    try:
        key, r = checked(args)
    except (Exception, SystemExit) as e:
        if not isinstance(e, bad) and not _is_format_error(e):
            raise
        return bad_input(why(e, args.root))
    code = 1 if r.contradictory or r.ends_moving >= 0.5 else 0
    if not args.json:
        print(f"{r.n} demos, camera {key.split('.')[-1]}. {r.sentence}")
        print(joint_table(r))
    if not args.compare:
        if args.json:
            print(json.dumps({"dataset": args.root, "camera": key, **to_dict(r)}, indent=2))
        return code
    other = argparse.Namespace(
        root=args.compare, repo_id=args.compare_repo_id, camera=args.compare_camera or args.camera
    )
    try:
        key_b, rb = checked(other)
        rows = changes(r, rb, (args.root, args.compare))
    except (Exception, SystemExit) as e:
        if not isinstance(e, bad) and not _is_format_error(e):
            raise
        return bad_input(
            "--compare " + why(e, args.compare).replace("--camera", "--compare-camera")
        )
    if args.json:
        a = {"dataset": args.root, "camera": key, **to_dict(r)}
        b = {"dataset": args.compare, "camera": key_b, **to_dict(rb)}
        print(
            json.dumps(
                {"a": a, "b": b, "changes": rows, "range_shifts": range_shifts(r, rb)}, indent=2
            )
        )
    else:
        said = EPISODES_NOTE in r.sentence  # the note once, not after each dataset
        sentence_b = rb.sentence.replace(" " + EPISODES_NOTE, "") if said else rb.sentence
        print(f"{args.compare}: {rb.n} demos, camera {key_b.split('.')[-1]}. {sentence_b}")
        print(compare(r, rb, (args.root, args.compare)))
    return code


def _reference_view(ds, key: str, episodes: int):
    """The training view: the typical first frame of up to `episodes` demos (HxWx3 uint8),
    and those first frames (to tell whether a live view is the same scene at all)."""
    import numpy as np

    from relia.view_check import reference_frame

    n = min(episodes, ds.meta.total_episodes)
    frames = []
    for e in range(n):
        img = ds[ds.meta.episodes[e]["dataset_from_index"]][key].numpy()  # CxHxW, 0-1
        frames.append((np.moveaxis(img, 0, -1) * 255).round().astype(np.uint8))
    return reference_frame(frames), frames


def _grab_frame(source: str, size: tuple[int, int] | None = None, settle_s: float = 1.5):
    """One settled RGB frame from an OpenCV camera (an index like "0", or a device path), at
    `size` (width, height) when given: OpenCV's default is often 640x480 whatever the camera
    was recorded at, and a stretched frame reads as shift and zoom."""
    import cv2

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    try:
        if not cap.isOpened():
            hint = (
                " (macOS: allow camera access for the app running this, in System Settings > "
                "Privacy & Security > Camera, then restart it)"
                if sys.platform == "darwin"
                else ""
            )
            raise OSError(f"could not open camera {source}{hint}")
        if size is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        bgr = _settled_frame(cap.read, settle_s)
    finally:
        cap.release()
    if bgr is None:
        raise OSError(f"could not read a frame from camera {source}")
    return bgr[..., ::-1]


def _grab_frame_or_exit(source: str, size: tuple[int, int] | None = None):
    try:
        return _grab_frame(source, size)
    except OSError as exc:
        raise SystemExit(f"relia: {exc}") from None


def _settled_frame(read, settle_s: float = 1.5, clock=None):
    """Read frames until auto-exposure settles: at least 10 frames and 0.5 s, then until the
    mean brightness of three frames in a row agrees within 2%, or `settle_s` runs out. UVC
    webcams can take over a second to settle, and an early frame reads as a darker scene.
    Returns the last good frame, or None if none was read."""
    import time

    clock = clock or time.monotonic
    start, frame, means, n = clock(), None, [], 0
    while True:
        ok, img = read()
        n += 1
        if ok and img is not None:
            frame = img
            means.append(float(img.mean()))
        elapsed = clock() - start
        if elapsed >= settle_s or (n >= 30 and frame is None):
            return frame
        last = means[-3:]
        if n >= 10 and elapsed >= 0.5 and len(last) == 3:
            if max(last) - min(last) <= 0.02 * max(max(last), 1.0):
                return frame


def _measure_view(cam: str, live, ref, frames):
    """Compare a live frame with the training view; print what moved and the warnings."""
    import numpy as np

    from relia.preflight import Warning_
    from relia.view_check import MATCH_WEAK, check_view, compare_view

    stretched = []
    if live.shape[:2] != ref.shape[:2]:
        from PIL import Image

        (lh, lw), (h, w) = live.shape[:2], ref.shape[:2]
        if abs((lw / lh) / (w / h) - 1) > 0.05:
            stretched = [Warning_("aspect", (
                f"{cam}: the camera gave {lw}x{lh} and the training frames are {w}x{h}, another "
                "shape: the frame is stretched to fit, so the shift and zoom below are not "
                f"trustworthy. Set the camera to {w}x{h}, as recorded (race-real: "
                f"--camera {cam}=INDEX:{w}x{h}); if it was asked and gave {lw}x{lh}, it may "
                "not support that size."
            ))]  # fmt: skip
            print(stretched[0].line())
        live = np.asarray(Image.fromarray(live).resize((w, h), Image.BILINEAR))
    v = compare_view(live, ref, frames)
    n = len(frames)
    if v.match is not None and v.match_floor is not None and v.match < v.match_floor:
        print(f"{cam} vs the first frame of {n} training episodes: another scene.")
        warnings = check_view(v)
        for w_ in warnings:
            print(w_.line())
        return v, stretched + warnings
    print(f"{cam} vs the first frame of {n} training episodes: moved {v.dx:+.1%} of the "
          f"width, {v.dy:+.1%} of the height; tilted {v.degrees:+.1f}°; {v.scale:.0%} of the "
          f"training size; brightness {v.light:.0%} of training.")  # fmt: skip
    if v.match is not None and v.match_floor is not None and v.match_floor < MATCH_WEAK:
        print(f"Scene not checked: the training first frames vary too much to tell another "
              f"scene apart (they match each other at {v.match_floor:.2f}).")  # fmt: skip
    elif v.match is not None:
        print(f"Same scene as training: edge match {v.match:.2f} (another scene scores below "
              f"{v.match_floor:.2f}).")  # fmt: skip
    warnings = check_view(v)
    for w_ in warnings:
        print(w_.line())
    if not warnings and not stretched:
        print("Within 3% shift, 3° tilt, 5% zoom and 20% light of training: no warning.")
    return v, stretched + warnings


def cmd_check_view(args) -> int:
    """Exit 1 only for a measured difference in view; bad input or a missing extra is exit 2."""
    try:
        return _check_view(args)
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        print(exc.code if exc.code.startswith("relia: ") else f"relia: {exc.code}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"relia: check-view: {_missing_extra(exc.name or 'lerobot')}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"relia: check-view could not read its input: {exc}", file=sys.stderr)
        return 2


def _check_view(args) -> int:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = _open_dataset(LeRobotDataset, args)
    key = _camera_key(ds, args.camera)
    ref, frames = _reference_view(ds, key, args.episodes)
    if args.capture is not None:
        live = _grab_frame_or_exit(str(args.capture), (ref.shape[1], ref.shape[0]))
    else:
        from PIL import Image

        live = np.asarray(Image.open(args.image).convert("RGB"))
    _, warnings = _measure_view(key.split(".")[-1], live, ref, frames)
    return 1 if warnings else 0


def _side_bounds(args) -> dict[str, dict] | None:
    """race-real --demos [--demos-b]: per checkpoint, the joint ranges of its own training demos.
    B is measured against --demos-b when it was trained on other demos, else against --demos."""
    if args.demos_b and not args.demos:
        raise SystemExit("relia: --demos-b needs --demos (A's training dataset)")
    if not args.demos:
        return None
    if args.demos_b and args.demos_b != args.demos and args.a == args.b:
        raise SystemExit(
            "relia: --a and --b are the same checkpoint, so they share one training dataset; "
            "drop --demos-b"
        )
    a = _demo_bounds(args, args.demos)
    b = _demo_bounds(args, args.demos_b) if args.demos_b and args.demos_b != args.demos else a
    return {args.a: a, args.b: b}


def _demo_bounds(args, demos: str) -> dict[str, tuple[float, float]]:
    """Each joint's range over a training dataset's actions, to measure a policy's commands
    against (never to clamp them)."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from relia.demos import action_names
    from relia.envelope import bounds

    ds = _open_dataset(LeRobotDataset, argparse.Namespace(root=demos, repo_id=args.demos_repo_id))
    actions = np.asarray(ds.hf_dataset["action"], dtype=np.float32)
    names = action_names(ds.meta.features["action"].get("names"), actions.shape[1])
    return bounds(actions, names)


def _start_limits(args) -> dict[str, tuple[float, float]] | None:
    """race-real --robot so101 --demos: where the training demos start, per joint; with
    --demos-b, the range covering both datasets' starts (one arm serves both checkpoints)."""
    if not args.demos:
        return None
    limits = _demo_starts(args, args.demos)
    if args.demos_b and args.demos_b != args.demos:
        other = _demo_starts(args, args.demos_b)
        if limits is None:
            return other
        other = other or {}
        limits = {
            j: (min(lo, other[j][0]), max(hi, other[j][1])) if j in other else (lo, hi)
            for j, (lo, hi) in limits.items()
        }
    return limits


def _demo_starts(args, demos: str) -> dict[str, tuple[float, float]] | None:
    """Each joint's range over the first frame of every training episode
    (`observation.state`), or None (said so) when the dataset has no joint state."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from relia.demos import action_names
    from relia.envelope import start_bounds

    ds = _open_dataset(LeRobotDataset, argparse.Namespace(root=demos, repo_id=args.demos_repo_id))
    if "observation.state" not in ds.meta.features or not ds.meta.total_episodes:
        print(f"{demos}: no observation.state, so the arm's start pose is not checked")
        return None
    state = np.asarray(ds.hf_dataset["observation.state"], dtype=np.float32)
    first = [int(e["dataset_from_index"]) for e in ds.meta.episodes]
    starts = state[first]
    names = action_names(ds.meta.features["observation.state"].get("names"), starts.shape[1])
    return start_bounds(starts, names)


def _view_preflight(args) -> dict:
    """race-real --demos: each --camera that the training dataset also has, grabbed live and
    compared with the training view before the arm moves. Stops on any warning unless --force.
    Returns what was measured, per camera, for the rows' setup."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = _open_dataset(
        LeRobotDataset, argparse.Namespace(root=args.demos, repo_id=args.demos_repo_id)
    )
    have = [k.split(".")[-1] for k in ds.meta.features if k.startswith("observation.images.")]
    live_cams = _cameras(args.camera)
    both = [c for c in live_cams if c in have]
    for c in live_cams:
        if c not in have:
            print(f"{c}: not in the training dataset, not checked (it has {have})")
    if not both:
        raise SystemExit(
            f"relia: none of the cameras {list(live_cams)} is in the training dataset, which has "
            f"{have}; name them as in training (--camera NAME=INDEX)"
        )
    view, blocked = {}, False
    for cam in both:
        ref, frames = _reference_view(ds, f"observation.images.{cam}", args.demos_episodes)
        live = _grab_frame_or_exit(live_cams[cam][0], live_cams[cam][1])
        v, warnings = _measure_view(cam, live, ref, frames)
        view[cam] = {
            "dx": round(float(v.dx), 4), "dy": round(float(v.dy), 4),
            "degrees": round(float(v.degrees), 2), "scale": round(float(v.scale), 4),
            "light": round(float(v.light), 4),
            "match": None if v.match is None else round(float(v.match), 3),
            "match_floor": None if v.match_floor is None else round(float(v.match_floor), 3),
            "warnings": [w.line().strip() for w in warnings],
        }  # fmt: skip
        blocked = blocked or bool(warnings)
    if blocked and not args.force:
        raise SystemExit("relia: fix the view before the arm moves (see above), or pass --force")
    return view


def _demo_tasks(args, demos: str) -> list[str]:
    """The task strings a training dataset records (lerobot keeps them as the index of
    meta.tasks)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = _open_dataset(LeRobotDataset, argparse.Namespace(root=demos, repo_id=args.demos_repo_id))
    tasks = getattr(ds.meta, "tasks", None)
    return [] if tasks is None else [str(t) for t in tasks.index]


def _prompt_preflight(args) -> bool:
    """race-real --robot so101 --demos: each language-conditioned checkpoint's prompt against
    the task strings of the dataset it was trained on. True when nothing differs."""
    from relia import preflight
    from relia.check import LANGUAGE_POLICIES
    from relia.robot_check import check_task_prompt

    prompt = args.instruction or args.task
    ok = True
    for policy, demos in dict.fromkeys(
        [(args.a, args.demos), (args.b, args.demos_b or args.demos)]
    ):
        try:
            config = preflight.load_config(policy)
        except (OSError, ValueError) as e:
            print(f"{policy}: prompt not checked (could not read its config.json: {e})")
            continue
        if config.get("type") not in LANGUAGE_POLICIES:
            continue
        tasks = _demo_tasks(args, demos)
        if not tasks:
            print(f"{policy}: prompt not checked ({demos} records no task strings)")
            continue
        for w in check_task_prompt(config, prompt, tasks):
            print(f"{policy}:")
            print(w.line())
            ok = False
    return ok


def cmd_sim_demos(args) -> int:
    from relia.so101_demo import record_dataset

    w, h = (int(v) for v in args.size.lower().split("x"))
    kept, tried, other = record_dataset(
        Path(args.out), args.n, args.seed, (h, w), args.task_text, other_grip=args.other_grip
    )
    print(f"{kept} scripted picks kept of {tried} tried -> {args.out} (a LeRobot dataset)")
    if args.other_grip:
        print(
            f"{other} of the {kept} ({other / max(kept, 1):.0%}) grip the other face "
            f"(asked for {args.other_grip:.0%})"
        )
    return 0


def cmd_race(args) -> int:
    from relia.race import race
    from relia.run import load, run_cell

    out = Path(args.out)
    names = (args.name_a, args.name_b)
    if _holds_rows(out, names):
        return 2
    runners = []
    for policy, name, instruction in (
        (args.a, args.name_a, args.instruction_a), (args.b, args.name_b, args.instruction_b)
    ):  # fmt: skip
        (out / name / "clips").mkdir(parents=True, exist_ok=True)
        m = load(policy, args.env, args.task, args.device)
        m.instruction = instruction

        def run(seeds, m=m, name=name):
            return run_cell(m, args.axis, args.severity, seeds, out / name, name, args.batch)

        runners.append(run)
    seeds = list(range(args.seed, args.seed + args.max))
    v, *_ = race(*runners, seeds, names=names, out=out, batch=args.batch, alpha=args.alpha)
    print(v.sentence)
    print(f"rows -> {out / args.name_a}/episodes.jsonl, {out / args.name_b}/episodes.jsonl")
    return 0


def cmd_verify(args) -> int:
    import tempfile

    from relia import setup, store
    from relia.run import load, run_cell
    from relia.verify import verify

    eps = store.read(Path(args.rows))
    first = eps[0]
    source = (first.setup or {}).get("source")
    if source:
        print(f"These rows were imported from {source}; rerun it there to check them.")
        return 2
    if (first.setup or {}).get("robot") == "so101-sim":
        return _verify_so101_sim(args, eps)
    from relia.axes import ENVS

    if first.env not in ENVS:  # before loading anything: an old so101-sim row has env "sim"
        why = (
            "a real arm's tries need the arm and a person"
            if first.env == "real"
            else f"env {first.env!r}" + ("" if first.setup else " with no recorded setup")
        )
        print(
            f"verify can't rerun these rows: {why} (it reruns {', '.join(sorted(ENVS))}, "
            "and so101-sim rows that record robot: so101-sim, as relia pick and race-real "
            "write them)."
        )
        return 2
    instruction = args.instruction or (first.setup or {}).get("instruction")
    m = load(args.policy or first.policy, first.env, first.task, args.device)
    m.instruction = instruction
    batch = (first.setup or {}).get("batch") or args.batch
    scratch = Path(tempfile.mkdtemp(prefix="relia-verify-"))
    (scratch / "clips").mkdir()

    def runner(cell, seeds):
        return run_cell(m, cell[0], cell[1], seeds, scratch, first.run, batch, "none")

    v = verify(eps, runner, sample=args.batches, batch=batch, seed=args.seed)
    print(v.sentence)
    now = setup.collect(str(m.policy.config.device), batch, instruction)
    changed = setup.changed_since(eps, now)
    if changed:
        print("Setup changed since these rows were made: " + "; ".join(changed))
    return 0 if v.identical == v.checked else 1


def _verify_so101_sim(args, eps) -> int:
    """Rows from `relia pick` or `race-real` on the simulated SO-101: rerun them one by one on
    their stored placements, with the camera size and time limit they were made with."""
    from dataclasses import replace

    from relia import real, setup
    from relia.lerobot_robot import LerobotRobot
    from relia.so101_sim import SO101Sim
    from relia.verify import verify

    made = eps[0].setup or {}
    from relia import scripted

    if {e.policy for e in eps} == {scripted.NAME}:
        return _verify_scripted(args, eps, made)
    missing = [k for k in ("sim_size", "max_s", "fps") if k not in made]
    if missing:
        print(f"These rows don't record {', '.join(missing)}; using --sim-size {args.sim_size}, "
              f"--max-s {args.max_s}, --fps {args.fps}.")  # fmt: skip
    size = made.get("sim_size", args.sim_size)
    w, h = (int(v) for v in size.lower().split("x"))
    max_s, fps = made.get("max_s", args.max_s), made.get("fps", args.fps)
    policies = sorted({args.policy or e.policy for e in eps})
    cells = sorted({e.cell for e in eps})
    if len(cells) > 1:
        raise SystemExit(f"relia: these rows mix stress cells {cells}; verify one at a time")
    from relia.perturb import StressedRobot

    by_pair = made.get("stress_seed") == "pair"  # older rows drew stress per placement
    sim = StressedRobot(SO101Sim(fps=fps, max_s=max_s, size=(h, w)), *cells[0], by_pair=by_pair)
    bot = LerobotRobot(sim, policies, eps[0].task, fps, max_s, args.device, realtime=False)
    if args.policy:
        eps = [replace(e, policy=args.policy) for e in eps]
    rerun = real.rerun(bot, eps, lambda: sim.params)
    v = verify(eps, rerun, sample=args.batches, batch=1, seed=args.seed)
    bot.disconnect()
    print(v.sentence)
    note = real.seeding_note(made, v.identical, v.checked)
    if note:
        print(note)
    now = setup.collect(setup.pick_device(args.device), 1) | real.SEEDING
    now |= {"robot": "so101-sim", "sim_size": size, "max_s": max_s, "fps": fps}
    changed = setup.changed_since(eps, now)
    if changed:
        print("Setup changed since these rows were made: " + "; ".join(changed))
    return 0 if v.identical == v.checked else 1


def _verify_scripted(args, eps, made) -> int:
    """Rows from `relia replay-scripted --robot so101-sim`: no checkpoint, so rerun the scripted
    plan on each stored placement and let the simulator judge it again."""
    from relia import real, setup
    from relia.scripted import Replay
    from relia.so101_sim import SO101Sim
    from relia.verify import verify

    fps, max_s = made.get("fps", args.fps), made.get("max_s", args.max_s)
    sim = SO101Sim(fps=fps, max_s=max_s, size=(60, 80))  # plans only; nothing renders
    v = verify(eps, real.rerun(Replay(sim), eps), sample=args.batches, batch=1, seed=args.seed)
    print(v.sentence)
    now = setup.collect("cpu", 1) | {"robot": "so101-sim", "fps": fps, "max_s": max_s}
    changed = setup.changed_since(eps, now)
    if changed:
        print("Setup changed since these rows were made: " + "; ".join(changed))
    return 0 if v.identical == v.checked else 1


def cmd_check(args) -> int:
    import tempfile
    import time

    from relia.axes import AXES
    from relia.check import advice, estimate
    from relia.run import load, run_cell

    m = load(args.policy, args.env, args.task, args.device)
    m.instruction = args.instruction
    cfg = m.policy.config
    params = sum(p.numel() for p in m.policy.parameters())
    inputs = ", ".join(cfg.input_features)
    print(f"Policy: {cfg.type}, {params / 1e6:.0f}M parameters, inputs {inputs}")
    for line in advice(cfg.type, args.instruction, args.env):
        print("Warning: " + line)
    out = Path(tempfile.mkdtemp(prefix="relia-check-"))
    (out / "clips").mkdir()
    seeds = [args.seed, args.seed + 1]
    run_cell(m, "baseline", 0.0, seeds, out, "check", 2, "none")  # warm-up: first call compiles
    t = time.time()
    eps = run_cell(m, "baseline", 0.0, seeds, out, "check", 2, "failures")
    s_per_ep = (time.time() - t) / len(eps)
    for e in eps:
        print(f"Episode seed {e.seed}: {'success' if e.success else e.label_text}, {e.steps} steps")
    guess = estimate(s_per_ep, 200, 40, len(AXES), 3).sentence
    print(f"{guess} (Timed on 2 episodes; batches of 10 usually run faster.)")
    print("Setup: " + ", ".join(f"{k} {v}" for k, v in eps[0].setup.items() if v is not None))
    return 0


def cmd_review(args) -> int:
    from relia import review

    run_dir = review.run_dir_of(args.run)
    srv = review.make_server(run_dir, port=args.port, per_label=args.per_label)
    print(f"Review {run_dir} at http://127.0.0.1:{srv.server_address[1]}  (Ctrl-C to stop)",
          flush=True)  # fmt: skip
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="relia", description=__doc__)
    from relia import __version__

    p.add_argument("--version", action="version", version=f"relia {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a policy through baseline + stress cells")
    r.add_argument("--policy", required=True, help="Hub id or local checkpoint dir")
    r.add_argument("--env", required=True, choices=sorted(ENVS))
    r.add_argument("--task", required=True, help="e.g. AlohaTransferCube-v0, PushT-v0")
    r.add_argument("--name", required=True, help="run name shown in reports")
    r.add_argument("--out", required=True, help="output folder (rows + clips)")
    r.add_argument("--n", type=int, default=200, help="baseline episodes")
    r.add_argument("--n-stress", type=int, default=40, help="episodes per stress cell")
    r.add_argument("--axes", default="all", help="comma list of stress axes, or 'all', or ''")
    r.add_argument("--severities", default=",".join(map(str, DEFAULT_SEVERITIES)))
    r.add_argument("--seed", type=int, default=1000)
    r.add_argument("--batch", type=int, default=10)
    r.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    r.add_argument("--clips", default="failures", choices=["failures", "none", "all"])
    r.add_argument(
        "--instruction",
        help="language prompt for VLA policies, as in their training data "
        "(lerobot's sim envs otherwise send the gym id, e.g. 'AlohaTransferCube-v0')",
    )
    r.set_defaults(fn=cmd_run)

    rep = sub.add_parser("report", help="one self-contained HTML report from one or more runs")
    rep.add_argument("runs", nargs="+", help="episodes.jsonl files")
    rep.add_argument("--out", help="HTML file to write (with --markdown: the card's file)")
    rep.add_argument(
        "--markdown", action="store_true", help="a paste-ready Markdown card instead of HTML"
    )
    rep.add_argument(
        "--combine",
        action="store_true",
        help="read files holding the same run and task (one per stress cell) as one run",
    )
    rep.add_argument("--title", default="Reliability report")
    rep.add_argument("--published", nargs="*", default=[], help="model-card rates, e.g. act=0.83")
    rep.set_defaults(fn=cmd_report)

    dm = sub.add_parser("demo", help="synthetic runs and a report in seconds (no GPU, no torch)")
    dm.add_argument("--out", default="relia-demo", help="folder for the demo rows and report")
    dm.set_defaults(fn=cmd_demo)

    c = sub.add_parser("compare", help="is B better than A? (paired on shared seeds)")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--axis", default="baseline", type=_compare_axis)
    c.add_argument("--severity", type=float, default=0.0)
    c.add_argument(
        "--sequential", action="store_true",
        help="anytime-valid test in seed order: where it would have stopped",
    )  # fmt: skip
    c.add_argument("--by-task", action="store_true", help="a paired verdict per task of a suite")
    c.add_argument(
        "--shared", action="store_true", help="pair on the seeds both runs share, however few"
    )
    c.add_argument(
        "--json", action="store_true",
        help="print the verdict as JSON (bad input: an error object, exit 2)",
    )  # fmt: skip
    c.set_defaults(fn=cmd_compare)

    g = sub.add_parser("gate", help="CI check: exit 1 if the candidate clearly regresses")
    g.add_argument("main", nargs="?", help="episodes.jsonl of the current policy")
    g.add_argument("candidate", nargs="?", help="episodes.jsonl of the candidate policy")
    g.add_argument(
        "--main",
        dest="main_files",
        nargs="+",
        metavar="FILE",
        help="the current policy's files, one per stress cell (relia pick folders)",
    )
    g.add_argument(
        "--candidate",
        dest="candidate_files",
        nargs="+",
        metavar="FILE",
        help="the candidate's files, one per stress cell",
    )
    g.add_argument("--alpha", type=float, default=0.05, help="family-wise false-fail rate")
    g.add_argument(
        "--json", action="store_true",
        help="print the verdict as JSON; exit codes stay 0 pass, 1 regression, 2 error",
    )  # fmt: skip
    g.set_defaults(fn=cmd_gate)

    rk = sub.add_parser("rank", help="rank 3+ policies: rank ranges, and which gaps are real")
    rk.add_argument("rows", nargs="+", help="episodes.jsonl files or run folders, or a .csv")
    rk.add_argument("--policy-col", action="append", help="CSV: policy column (repeat to join)")
    rk.add_argument("--score-col", help="CSV: score column, 0 to 1 or true/false")
    rk.add_argument("--group-col", help="CSV: task column; trials resample within it")
    rk.add_argument("--slot-col", help="CSV: column pairing trials across policies (seed)")
    rk.add_argument("--seed", type=int, default=0, help="resampling seed")
    rk.add_argument("--json", action="store_true", help="the ranking as JSON (errors too, exit 2)")
    rk.set_defaults(fn=cmd_rank)

    ra = sub.add_parser("race", help="run A and B on the same seeds until the paired test decides")
    ra.add_argument("--a", required=True, help="current policy (Hub id or checkpoint dir)")
    ra.add_argument("--b", required=True, help="candidate policy")
    ra.add_argument("--name-a", default="a")
    ra.add_argument("--name-b", default="b")
    ra.add_argument("--env", required=True, choices=sorted(ENVS))
    ra.add_argument("--task", required=True)
    ra.add_argument("--out", required=True, help="folder; rows go to <out>/<name>/episodes.jsonl")
    ra.add_argument("--max", type=int, default=500, help="episode budget per policy")
    ra.add_argument("--axis", default="baseline", type=_axis_spec)
    ra.add_argument("--severity", type=float, default=0.0)
    ra.add_argument("--alpha", type=float, default=0.05)
    ra.add_argument("--seed", type=int, default=1000)
    ra.add_argument("--batch", type=int, default=10)
    ra.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ra.add_argument("--instruction-a")
    ra.add_argument("--instruction-b")
    ra.set_defaults(fn=cmd_race)

    rr = sub.add_parser(
        "race-real",
        help="compare two policies on a real robot: you reset and mark, it stops when clear",
    )
    rr.add_argument("--a", required=True, help="current policy (Hub id or checkpoint dir)")
    rr.add_argument("--b", required=True, help="candidate policy")
    rr.add_argument("--name-a", default="a")
    rr.add_argument("--name-b", default="b")
    rr.add_argument("--task", required=True, help='what the robot does, e.g. "cube into bin"')
    rr.add_argument("--out", required=True, help="folder; rerun with it to resume a session")
    rr.add_argument("--workspace", default="200x150", help="placement area in mm, WIDTHxDEPTH")
    rr.add_argument("--yaw", default="0-90", help="object rotation range in degrees, LO-HI")
    rr.add_argument("--snap-mm", type=float, default=10.0)
    rr.add_argument("--snap-deg", type=float, default=15.0)
    rr.add_argument("--max", type=int, default=100, help="pair budget")
    rr.add_argument("--seed", type=int, default=1000, help="fixes placements and order")
    rr.add_argument("--alpha", type=float, default=0.05)
    rr.add_argument("--robot", choices=["fake", "sim", "so101", "so101-sim"], default="so101")
    rr.add_argument("--fake", default="0.8,0.4", help="fake robot success rates for A,B")
    rr.add_argument("--sim-env", choices=sorted(ENVS), default="aloha", help="--robot sim")
    rr.add_argument("--sim-task", default="AlohaTransferCube-v0", help="--robot sim")
    rr.add_argument(
        "--sim-size", default="320x240", help="--robot so101-sim cameras, as in sim-demos"
    )
    rr.add_argument("--port", help="--robot so101: the follower's serial port")
    rr.add_argument("--robot-id", default="follower", help="calibration id from lerobot-calibrate")
    rr.add_argument(
        "--camera", action="append", help="NAME=INDEX[:WxH], named as in the policy's training"
    )
    rr.add_argument(
        "--force", action="store_true", help="run even if check-robot or the view check blocks"
    )
    rr.add_argument(
        "--demos",
        help="--robot so101 or so101-sim: training dataset (folder or owner/name). A real arm's "
        "cameras are checked against it before the arm moves; on both, each episode records "
        "joints commanded past the demos' range (commands are never changed)",
    )
    rr.add_argument(
        "--demos-b",
        help="B's training dataset when it differs from A's: B's commands are measured against "
        "B's own demos (default: --demos for both)",
    )
    rr.add_argument("--demos-repo-id", default="local/dataset", help="a local --demos repo id")
    rr.add_argument("--demos-episodes", type=int, default=20, help="training episodes to compare")
    rr.add_argument("--fps", type=int, default=30)
    rr.add_argument("--max-s", type=float, default=30.0, help="episode time limit, seconds")
    rr.add_argument("--operator", default="operator", help="who marks success (in the rows)")
    rr.add_argument("--instruction", help="language instruction for VLAs; default --task")
    rr.add_argument("--device", default="auto")
    rr.add_argument(
        "--blind", action="store_true", help='marking shows "first"/"second", not the policy'
    )
    rr.add_argument("--sheet", help="write the printable placement sheet to this file and exit")
    rr.set_defaults(fn=cmd_race_real)

    pk = sub.add_parser(
        "pick", help="several checkpoints on the same seeds; drop each as soon as one beats it"
    )
    pk.add_argument("--policy", action="append", required=True, help="checkpoint (repeat 2+)")
    pk.add_argument("--name", action="append", help="one per --policy; default: last path part")
    pk.add_argument("--env", required=True, choices=[*sorted(ENVS), "so101-sim"])
    pk.add_argument("--task", required=True)
    pk.add_argument("--out", required=True)
    pk.add_argument("--max", type=int, default=300, help="episode budget per checkpoint")
    pk.add_argument("--batch", type=int, default=10)
    pk.add_argument("--seed", type=int, default=1000)
    pk.add_argument("--alpha", type=float, default=0.05)
    pk.add_argument("--device", default="auto")
    pk.add_argument("--axis", default="baseline", type=_axis_spec,
                    help="run every checkpoint under this stress axis; join axes with + to "
                    "combine them (brightness+camera_shift)")  # fmt: skip
    pk.add_argument("--severity", type=float, default=1.0, help="with --axis: 0..1")
    pk.add_argument("--max-s", type=float, default=10.0, help="so101-sim: episode time limit")
    pk.add_argument("--sim-size", default="320x240", help="so101-sim cameras, as in sim-demos")
    pk.add_argument("--clips", choices=["none", "failures", "all"],
                    help="save clips of these episodes for report and review (default: failures "
                    "on gym envs, none on so101-sim, where it's the front camera as the policy "
                    "saw it)")  # fmt: skip
    pk.set_defaults(fn=cmd_pick)

    sd = sub.add_parser(
        "sim-demos", help="record scripted picks on the simulated SO-101 as a LeRobot dataset"
    )
    sd.add_argument("--out", required=True, help="dataset folder (outside git)")
    sd.add_argument("--n", type=int, default=100, help="successful episodes to keep")
    sd.add_argument("--seed", type=int, default=7, help="placements; evaluate with another seed")
    sd.add_argument("--size", default="320x240", help="camera WIDTHxHEIGHT")
    sd.add_argument("--task-text", default="pick up the box")
    sd.add_argument(
        "--other-grip", type=_share, default=0.0,
        help="share of demos gripping across an adjacent face, 90 degrees of roll away (0-1)",
    )  # fmt: skip
    sd.set_defaults(fn=cmd_sim_demos)

    ck = sub.add_parser("check", help="first-run check: load, 2 episodes, traps, time estimate")
    ck.add_argument("--policy", required=True)
    ck.add_argument("--env", required=True, choices=sorted(ENVS))
    ck.add_argument("--task", required=True)
    ck.add_argument("--instruction", help="language prompt for VLA policies")
    ck.add_argument("--seed", type=int, default=1000)
    ck.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ck.set_defaults(fn=cmd_check)

    cd = sub.add_parser(
        "check-demos", help="before training: contradictory demos, demos cut off mid-motion"
    )
    cd.add_argument("root", help="a LeRobot dataset folder, or a Hub dataset id (owner/name)")
    cd.add_argument("--repo-id", default="local/dataset", help="a local folder's repo id")
    cd.add_argument(
        "--camera",
        help="camera whose first frame compares scenes (default: front, or the only one)",
    )
    cd.add_argument(
        "--compare",
        metavar="DATASET",
        help="a second dataset of the same task: each joint's share, this one -> that one",
    )
    cd.add_argument("--compare-repo-id", default="local/dataset", help="its repo id, if a folder")
    cd.add_argument("--compare-camera", help="its camera (default: --camera)")
    cd.add_argument(
        "--stats-only",
        action="store_true",
        help="only meta/info.json and meta/stats.json: near-zero std, features without stats, "
        "broken stats (no lerobot or torch needed)",
    )
    cd.add_argument(
        "--json", action="store_true", help="print the check as JSON (episode indices included)"
    )
    cd.set_defaults(fn=cmd_check_demos)

    cv = sub.add_parser(
        "check-view", help="before a session: has the camera or light moved since training?"
    )
    cv.add_argument("root", help="the policy's training dataset: a folder or a Hub id (owner/name)")
    cv.add_argument("--repo-id", default="local/dataset", help="a local folder's repo id")
    cv.add_argument("--camera", help="dataset camera to compare (default: front, or the only one)")
    live = cv.add_mutually_exclusive_group(required=True)
    live.add_argument("--image", help="a live frame saved as an image, arm at rest")
    live.add_argument("--capture", type=int, help="OpenCV camera index to grab a live frame from")
    cv.add_argument("--episodes", type=int, default=20, help="training episodes to compare with")
    cv.set_defaults(fn=cmd_check_view)

    rs = sub.add_parser(
        "replay-scripted", help="the scripted pick on the arm or its sim: is the setup right?"
    )
    rs.add_argument("--robot", choices=["so101", "so101-sim"], default="so101-sim")
    rs.add_argument("--port", help="--robot so101: the follower's serial port")
    rs.add_argument("--robot-id", default="follower", help="the name given to lerobot-calibrate")
    rs.add_argument("--seed", type=int, default=2000, help="placements; use the same for both")
    rs.add_argument("--max", type=int, default=20, help="placements to run")
    rs.add_argument("--out", required=True, help="rows go to <out>/scripted/episodes.jsonl")
    rs.add_argument("--operator", default="operator", help="who marks the arm's episodes")
    rs.add_argument("--task", default="pick up the box")
    rs.add_argument("--fps", type=int, default=30)
    rs.add_argument("--max-s", type=float, default=10.0, help="simulator episode limit")
    rs.set_defaults(fn=cmd_replay_scripted)

    ve = sub.add_parser("verify", help="rerun a sample of stored batches; exit 1 if any differ")
    ve.add_argument("rows", help="episodes.jsonl to check")
    ve.add_argument("--batches", type=int, default=3, help="stored batches to rerun")
    ve.add_argument("--seed", type=int, default=0, help="which batches get sampled")
    ve.add_argument("--policy", help="override the policy path stored in the rows")
    ve.add_argument("--instruction", help="override the VLA instruction stored in the rows")
    ve.add_argument("--batch", type=int, default=10, help="batch size if rows did not record it")
    ve.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ve.add_argument("--sim-size", default="320x240", help="so101-sim rows that don't record it")
    ve.add_argument("--max-s", type=float, default=10.0, help="so101-sim rows that don't record it")
    ve.add_argument("--fps", type=int, default=30, help="so101-sim rows that don't record it")
    ve.set_defaults(fn=cmd_verify)

    rv = sub.add_parser("review", help="local page to confirm or relabel failure labels")
    rv.add_argument(
        "run", help="run folder (with episodes.jsonl and clips/), or its episodes.jsonl"
    )
    rv.add_argument("--port", type=int, default=8800)
    rv.add_argument("--per-label", type=int, default=5, help="failures sampled per label")
    rv.set_defaults(fn=cmd_review)

    re_ = sub.add_parser(
        "race-eval", help="run two lerobot-eval commands on the same seeds until the test decides"
    )
    re_.add_argument("--a", required=True, help="lerobot-eval command for policy A, quoted")
    re_.add_argument("--b", required=True, help="lerobot-eval command for policy B, quoted")
    re_.add_argument("--name-a", default="a")
    re_.add_argument("--name-b", default="b")
    re_.add_argument("--env", required=True, help="lerobot env type, e.g. libero")
    re_.add_argument("--out", required=True)
    re_.add_argument("--chunk", type=int, default=10, help="seeds per chunk (each task)")
    re_.add_argument("--max", type=int, default=200, help="seed budget (each task)")
    re_.add_argument("--seed", type=int, default=1000)
    re_.add_argument("--alpha", type=float, default=0.05)
    re_.add_argument(
        "--policy-type", help="e.g. smolvla: refuse a language policy given the gym id"
    )
    re_.add_argument("--strict", action="store_true", help="don't start if check-eval finds traps")
    re_.set_defaults(fn=cmd_race_eval)

    dr = sub.add_parser(
        "drift", help="after deployment: alarm when the success rate drops below its baseline"
    )
    dr.add_argument("rows", help="deployed episodes (episodes.jsonl or its folder), in order")
    dr.add_argument("--baseline-rate", type=float, help="success rate to hold, e.g. 0.85")
    dr.add_argument("--baseline", help="earlier run whose 95%% lower bound is the baseline")
    dr.add_argument("--alpha", type=float, default=0.05)
    dr.add_argument("--json", action="store_true", help="verdict as JSON (errors too, exit 2)")
    dr.set_defaults(fn=cmd_drift)

    cr = sub.add_parser(
        "check-robot", help="before a real session: does the policy get the inputs it trained on?"
    )
    cr.add_argument("--policy", action="append", required=True, help="checkpoint (repeatable)")
    cr.add_argument("--camera", action="append", help="NAME=INDEX[:WxH] as for race-real")
    cr.add_argument("--rename-map", help="robot -> policy feature names, as lerobot's --rename_map")
    cr.set_defaults(fn=cmd_check_robot)

    cc = sub.add_parser(
        "check-calibration",
        help="SO-101: does lerobot's calibration put the joint zeros where the simulator's are?",
    )
    cc.add_argument(
        "calibration",
        help="lerobot calibration JSON, e.g. "
        "~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json",
    )
    cc.add_argument(
        "--against",
        metavar="RECORDED_JSON",
        help="the calibration the demos were recorded with: compare joint by joint (any robot) "
        "instead of against the simulator",
    )
    cc.add_argument("--tolerance", type=float, default=5.0, help="degrees")
    cc.set_defaults(fn=cmd_check_calibration)

    gd = sub.add_parser(
        "guard",
        help="before a session: run the checks, then start your command only if they pass",
        description="relia guard [checks] -- <command ...>: runs each check asked for; any "
        "failure stops the command from starting (exit 1). Without a command it is a gate.",
    )
    gd.add_argument("--calibration", help="lerobot calibration JSON (as check-calibration)")
    gd.add_argument(
        "--calibration-ref",
        help="--calibration: the calibration recorded with the demos, compared joint by joint",
    )
    gd.add_argument("--tolerance", type=float, default=5.0, help="--calibration: degrees")
    gd.add_argument("--ref-image", help="reference frame (.png/.jpg via Pillow, or .npy)")
    gd.add_argument("--live-image", help="a live frame saved now, same size as the reference")
    gd.add_argument("--capture", help="or grab the live frame from this OpenCV camera index")
    gd.add_argument("--policy", action="append", help="checkpoint, as check-robot (repeatable)")
    gd.add_argument("--camera", action="append", help="--policy: NAME=INDEX[:WxH]")
    gd.add_argument("--rename-map", help="--policy: robot -> policy feature names")
    gd.add_argument("--eval-cmd", help="a lerobot-eval command, quoted, checked as check-eval")
    gd.add_argument("--force", action="store_true", help="start the command even if a check fails")
    gd.add_argument("--json", action="store_true", help="verdict as JSON when nothing is started")
    gd.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to start")
    gd.set_defaults(fn=cmd_guard)

    cp = sub.add_parser(
        "check-pose",
        help="SO-101, before the first scripted pick: does each joint move as the simulator says?",
    )
    cp.add_argument("--robot", choices=["so101", "so101-sim"], default="so101")
    cp.add_argument("--port", help="--robot so101: the follower's serial port")
    cp.add_argument("--robot-id", default="follower", help="the name given to lerobot-calibrate")
    cp.add_argument("--out", required=True, help="pictures and check-pose.json go here")
    cp.add_argument("--step", type=float, default=20.0, help="degrees each joint turns")
    cp.add_argument("--seconds", type=float, default=3.0, help="each move takes at least this")
    cp.add_argument("--tolerance", type=float, default=5.0, help="degrees off the goal allowed")
    cp.set_defaults(fn=cmd_check_pose)

    ce = sub.add_parser("check-eval", help="check a lerobot-eval command for known setup traps")
    ce.add_argument("cmd", help="the lerobot-eval command, quoted")
    ce.add_argument("--strict", action="store_true", help="exit 1 if anything is found (for CI)")
    ce.add_argument("--json", action="store_true", help="warnings as JSON (errors too, exit 2)")
    ce.set_defaults(fn=cmd_check_eval)

    im = sub.add_parser(
        "import",
        help="turn lerobot-eval output, an inspect-robots log or a CSV into rows for compare/gate",
    )
    im.add_argument(
        "path",
        help="a lerobot-eval output folder (or eval_info.json), an inspect-robots log, or a .csv "
        "with a success column (optional: seed or episode, task, axis, severity, label, steps)",
    )
    im.add_argument("--name", required=True, help="run name for these rows")
    im.add_argument("--policy", help="the checkpoint evaluated (needed for lerobot-eval output)")
    im.add_argument("--env", help="lerobot env type, e.g. libero (needed for lerobot-eval output)")
    im.add_argument("--scorer", help="inspect-robots: which scorer decides success")
    im.add_argument(
        "--threshold", type=float, default=1.0, help="inspect-robots: success at or above"
    )
    im.add_argument("--out", required=True, help="folder for episodes.jsonl")
    im.add_argument("--seed", type=int, default=1000, help="the --seed lerobot-eval ran with")
    im.add_argument("--task", help="task name, for older output that records none")
    im.add_argument("--policy-type", help="e.g. smolvla: refuse a language policy given the gym id")
    im.add_argument("--append", action="store_true", help="add a chunk run with another --seed")
    im.set_defaults(fn=cmd_import)

    rl = sub.add_parser("relabel", help="recompute failure labels from stored rewards")
    rl.add_argument("runs", nargs="+", help="episodes.jsonl files")
    rl.add_argument("--dry-run", action="store_true", help="count changes, write nothing")
    rl.set_defaults(fn=cmd_relabel)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out) if isinstance(getattr(args, "out", None), str) else None
    had_out = out is not None and out.exists()
    from relia.store import BadRows

    try:
        try:
            return args.fn(args)
        except ModuleNotFoundError as e:
            import importlib.util

            root = (e.name or "").split(".")[0]
            if root not in SIM_MODULES or importlib.util.find_spec(root) is not None:
                raise  # installed but missing a part: a version problem, show the trace
            if out is not None and not had_out and out.is_dir() and not any(out.iterdir()):
                out.rmdir()  # made before the import failed: leave nothing behind
            msg = _missing_extra(e.name or "a simulator package")
            return _json_error(msg) if getattr(args, "json", False) else _input_error(msg)
        except (OSError, BadRows) as e:  # a missing file or a bad rows file: one line, no trace
            if os.environ.get("RELIA_DEBUG"):
                raise
            msg = f"{args.cmd}: {e}"
            return _json_error(msg) if getattr(args, "json", False) else _input_error(msg)
    except Exception as e:  # a crash is never exit 1, which scripts read as a measured result
        import traceback

        traceback.print_exc()
        first = next((x.strip() for x in str(e).splitlines() if x.strip()), "")
        msg = f"relia {args.cmd} crashed: {type(e).__name__}: {first}"  # the rest is above
        if getattr(args, "json", False):
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

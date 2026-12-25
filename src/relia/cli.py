"""Reliability checks for robot policies.

Before a run: audit the dataset, the eval command, the policy server and the robot's setup.
After it: compare, rank and gate results with intervals."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from relia.checks.calibration import check_file as _calibration_check
from relia.checks.camera import grab_frame_or_exit as _grab_frame_or_exit
from relia.checks.camera import measure_view as _measure_view
from relia.checks.camera import parse_cameras as _cameras
from relia.checks.guard import run_checks as _guard_checks
from relia.checks.robot_check import report_policies as _robot_checks
from relia.core.axes import ENVS
from relia.core.install import install_hint

DEFAULT_SEVERITIES = (0.25, 0.5, 1.0)

# `relia --help` lists the commands by the stage of work they serve, as docs/commands.md does.
HELP_GROUPS = (
    ("Start and audit", ("demo", "check-demos", "check-eval", "check-server", "import")),
    ("Compare, rank and gate", ("compare", "rank", "gate", "transfer", "drift", "report")),
    ("Real robot and pre-session guard", ("guard", "check-robot", "check-calibration",
                                          "check-view", "check-pose", "replay-scripted",
                                          "race-real")),
    ("Simulate, stress-test and race", ("check", "run", "race", "race-eval", "pick", "sim-demos")),
    ("Verify and audit labels", ("verify", "review", "relabel")),
)  # fmt: skip


def _grouped_help(sub) -> str:
    """The commands block of `relia --help`: one group per stage, each command with its line.
    A command missing from HELP_GROUPS still shows, under "Other" (a test keeps that empty)."""
    lines = {a.dest: a.help or "" for a in sub._choices_actions}
    width = max(map(len, lines)) + 2
    out, seen = ["commands:"], set()
    for title, names in HELP_GROUPS:
        out.append(f"  {title}:")
        for name in names:
            if name in lines:
                out.append(f"    {name:<{width}}{lines[name]}")
                seen.add(name)
    rest = [n for n in lines if n not in seen]
    if rest:
        out.append("  Other:")
        out += [f"    {n:<{width}}{lines[n]}" for n in rest]
    out.append("")
    out.append(
        "Run `relia <command> --help` for a command's options; docs/commands.md has examples."
    )
    return "\n".join(out)


def _cells(axes: list[str], severities: list[float]) -> list[tuple[str, float]]:
    cells = [("baseline", 0.0)]
    cells += [(a, s) for a in axes for s in severities if a != "baseline"]
    return cells


def cmd_run(args) -> int:
    from relia.core import store
    from relia.core.axes import AXES
    from relia.sim.run import load, run_cell

    out = Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    rows = out / "episodes.jsonl"
    from relia.core.axes import axis_name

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
    from relia.core.report import summary_text

    print(f"rows -> {rows}")
    print(summary_text([rows]))
    return 0


def cmd_report(args) -> int:
    from collections import Counter

    from relia.core.report import load_runs, markdown_card, score_notes, write_report

    as_json = getattr(args, "json", False)
    metric = getattr(args, "metric", "success")

    def fail(msg: str) -> int:
        if as_json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    if as_json and args.markdown:
        return fail("--json and --markdown are separate outputs: pick one")
    published = {}
    for item in args.published:
        name, _, value = item.partition("=")
        try:
            rate = float(value)
        except ValueError:
            rate = -1.0
        if not name or not 0 <= rate <= 1:
            return fail(f"--published takes name=rate with a rate from 0 to 1, got {item!r}")
        published[name] = rate
    files = [Path(r) for r in args.runs]
    notes: list[str] = []
    try:
        runs, _ = load_runs(files, args.combine, notes)
    except (OSError, ValueError) as e:
        return fail(str(e))
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    if not runs:
        return fail(f"no rows in {', '.join(map(str, files))}")
    names = Counter((eps[0].run, eps[0].task) for eps in runs.values())
    split = sorted(run for (run, _), n in names.items() if n > 1)
    if split:  # one run's cells in separate files: each would read as its own run
        print(
            f"relia: {', '.join(split)} spans several files, each reported as its own run; "
            "add --combine to read them as one",
            file=sys.stderr,
        )
    if metric == "score":
        for eps in runs.values():
            if all(e.score is None for e in eps):
                return fail(
                    f"--metric score needs rows that record a score; {eps[0].run}'s {len(eps)} "
                    "rows record no score: report on --metric success"
                )
        for note in score_notes(runs):
            print(f"note: {note}", file=sys.stderr)
    if as_json:
        import json

        from relia.core.report import report_data

        try:
            data = report_data(files, published=published, combine=args.combine, metric=metric)
        except (OSError, ValueError) as e:
            return fail(str(e))
        text = json.dumps(data, indent=1, sort_keys=True) + "\n"
        if args.out:
            Path(args.out).write_text(text)
            print(f"bundle -> {args.out}", file=sys.stderr)
        else:
            print(text, end="")
        return 0
    if args.markdown:
        card = markdown_card(files, published=published, combine=args.combine, metric=metric)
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
        files, Path(args.out), title=args.title, published=published, combine=args.combine,
        metric=metric,
    )  # fmt: skip
    print(f"report -> {path}")
    return 0


def cmd_demo(args) -> int:
    from relia.core.demo import write_demo
    from relia.core.gate import gate
    from relia.core.report import summary_text, write_report

    out = Path(args.out)
    if any((out / n / "episodes.jsonl").exists() for n in ("current", "candidate")):
        print(f"relia: {out} already holds demo rows; pick another --out or delete it")
        return 2
    a, b = write_demo(out)
    print(summary_text([a, b]))  # it opens with the made-up-data notice
    from relia.core import store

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


def _compare_scores(a, b, args, min_share, notes) -> int:
    """compare --metric score: mean partial credit in [0, 1] (store.score), the interval of the
    mean difference, or with --sequential the betting e-process on paired scores."""
    from relia.core import store
    from relia.core.report import paired_outcomes, paired_starts, repeat_note, seed_order_pairs
    from relia.core.setup import differences
    from relia.core.stats import compare_scores, sequential_paired_scores

    key = store.cell_key(args.axis, args.severity)
    names = (a[0].run, b[0].run)
    ca, cb = [e for e in a if e.cell == key], [e for e in b if e.cell == key]
    fallback = {"a": sum(e.score is None for e in ca), "b": sum(e.score is None for e in cb)}
    said = [
        f"{n} of {run}'s rows record no score: they count as 1 for a success and 0 for a "
        "failure, as with --metric success"
        for run, n in ((names[0], fallback["a"]), (names[1], fallback["b"]))
        if n
    ]
    if args.sequential:
        sa, sb, total = seed_order_pairs(ca, cb, store.score)
        if not sa:
            msg = "--sequential needs runs that share seeds in this cell"
            return _json_error(msg) if args.json else _input_error(msg)
        v = sequential_paired_scores(sa, sb, names=names)
        note = repeat_note(len(sa), total) if len(sa) < total else None
        if args.json:
            return _print_json({
                "run_a": names[0], "run_b": names[1], "mode": "sequential", "metric": "score",
                "axis": args.axis, "severity": args.severity, "pairs_used": len(sa),
                "pairs_total": total, "stopped_at": v.stopped_at, "e_value": v.e_value,
                "verdict": v.decision, "sentence": v.sentence, "repeat_note": note,
                "score_fallback": fallback, "notices": notes, "setup_differs": differences(a, b),
                "completeness": _completeness(a, b),
            })  # fmt: skip
        print(v.sentence)
        for line in [note, *said]:
            if line:
                print(line)
        if diff := differences(a, b):
            print("Setup differs: " + "; ".join(diff))
        return 0
    oa, ob, paired = paired_outcomes(a, b, args.axis, args.severity, min_share, store.score)
    clusters = paired_starts(a, b, args.axis, args.severity, min_share) if paired else None
    v = compare_scores(oa, ob, paired=paired, names=names, clusters=clusters)
    pairing = _pairing_note(a, b, args.axis, args.severity, paired, len(oa), clusters)
    if args.json:
        return _print_json({
            "run_a": names[0], "run_b": names[1], "metric": "score", "axis": args.axis,
            "severity": args.severity, "paired": paired, "n_a": len(oa), "n_b": len(ob),
            "mean_a": sum(oa) / len(oa), "mean_b": sum(ob) / len(ob), "diff": v.diff,
            "diff_ci": list(v.diff_ci), "verdict": v.decision,
            "episodes_needed": v.more_trials, "sentence": v.sentence, "pairing": pairing,
            "score_fallback": fallback, "notices": notes, "setup_differs": differences(a, b),
                "completeness": _completeness(a, b),
        })  # fmt: skip
    print(v.sentence)
    print(pairing)
    for line in said:
        print(line)
    if diff := differences(a, b):
        print("Setup differs: " + "; ".join(diff))
    return 0


def _compare_task_scores(a, b, args, notes) -> int:
    """compare --by-task --metric score: each task's mean partial credit at baseline."""
    from dataclasses import asdict

    from relia.core.report import per_task_scores
    from relia.core.setup import differences

    def bad(msg: str) -> int:
        return _json_error(msg) if args.json else _input_error(msg)

    if args.axis != "baseline":
        return bad("--by-task --metric score reads baseline episodes only: drop --axis")
    an, bn = a[0].run, b[0].run
    rows = per_task_scores(a, b)
    if not rows:
        return bad(f"{an} and {bn} share no task at baseline on the same seeds")
    fallback, said = {}, []
    for side, eps in (("a", a), ("b", b)):
        base = [e for e in eps if e.cell == ("baseline", 0.0)]
        n = fallback[side] = sum(e.score is None for e in base)
        if n == len(base):
            return bad(
                f"--metric score needs rows that record a score; {base[0].run}'s {n} rows record "
                "no score: compare on --metric success"
            )
        if n:
            said.append(
                f"{n} of {base[0].run}'s rows record no score: they count as 1 for a success and "
                "0 for a failure, as with --metric success"
            )
    if args.json:
        tasks = []
        for r in rows:
            d = asdict(r)
            lo, hi = d.pop("lo"), d.pop("hi")
            tasks.append({**d, "diff_ci": [lo, hi]})
        return _print_json({
            "run_a": an, "run_b": bn, "mode": "by_task", "metric": "score",
            "correction": "bonferroni", "tasks": tasks, "score_fallback": fallback,
            "notices": notes, "setup_differs": differences(a, b),
                "completeness": _completeness(a, b),
        })  # fmt: skip
    s = "s" * (len(rows) != 1)
    print(
        f"{bn} − {an} by task on mean score (0 to 1) at baseline, change in points with intervals "
        f"for all {len(rows)} task{s} at once (Bonferroni):"
    )
    wide = max(24, *(len(r.task) for r in rows))
    for r in rows:
        v = {"B better": f"{bn} better", "A better": f"{an} better"}.get(r.verdict, r.verdict)
        print(
            f"  {r.task:<{wide}} {r.mean_a:.3f} {r.mean_b:.3f}  n={r.n:<4} "
            f"{r.diff * 100:+.0f} ({r.lo * 100:+.0f} to {r.hi * 100:+.0f})  {v}"
        )
    for line in [*(f"{r.task}: {r.note}" for r in rows if r.note), *said]:
        print(line)
    if diff := differences(a, b):
        print("Setup differs: " + "; ".join(diff))
    return 0


def _compare_json(a, b, args, oa, ob, paired, clusters, v, notes) -> int:
    """compare --json: the verdict and the numbers behind it, as the text prints them."""
    import json

    from relia.core.setup import differences
    from relia.core.stats import wilson

    print(json.dumps({
        "run_a": a[0].run, "run_b": b[0].run, "axis": args.axis, "severity": args.severity,
        "paired": paired, "n_a": len(oa), "n_b": len(ob), "k_a": sum(oa), "k_b": sum(ob),
        "rate_a": sum(oa) / len(oa) if oa else None, "rate_b": sum(ob) / len(ob) if ob else None,
        "ci_a": list(wilson(sum(oa), len(oa))), "ci_b": list(wilson(sum(ob), len(ob))),
        "diff": v.diff, "diff_ci": list(v.diff_ci), "verdict": v.decision,
        "p_value": v.p_value, "episodes_needed": v.more_trials, "sentence": v.sentence,
        "pairing": _pairing_note(a, b, args.axis, args.severity, paired, len(oa), clusters),
        "notices": notes, "setup_differs": differences(a, b),
                "completeness": _completeness(a, b),
        "sim_to_real": _sim_to_real(a, b, oa, ob, paired),
    }, indent=1))  # fmt: skip
    return 0


def _sim_to_real(a, b, oa, ob, paired: bool) -> dict | None:
    """A paired sim run against an arm run: per placement, where it succeeded. None otherwise
    (made-up rows, a fake-robot rehearsal, or runs that mix places)."""
    from relia.core.demo import is_synthetic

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
    from relia.core import store

    key = store.cell_key(axis, severity)
    sa = {e.slot for e in a if e.cell == key}
    sb = {e.slot for e in b if e.cell == key}
    unit = "placements" if any(e.params.get("placement") for e in a) else "seeds"
    if paired and any(e.params.get("seed_assumed") for e in (*a, *b)):
        note = (
            f"Paired on episode order ({n} pairs): a run recorded no seeds, so this assumes both "
            "used the same lerobot-eval --seed; if not, relia import --seed pairs them right."
        )
    elif paired and any((e.setup or {}).get("source") == "isaaclab-arena" for e in (*a, *b)):
        note = (
            f"Paired on the {n} (env, episode) slots both runs share: this assumes both used the "
            "same IsaacLab-Arena seed and number of envs, so a slot starts from the same state."
        )
    elif paired:
        note = f"Paired on the {n} {unit} both runs share."
    if paired:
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


def _gate_head(r, candidate: str, current: str, alpha: float, metric: str = "success") -> str:
    """The gate's first line, the same wherever a gate verdict is printed."""
    head = "PASS" if r.ok else "FAIL"
    on = ", on mean score" if metric == "score" else ""
    return (
        f"{head}: {candidate} vs {current}, {len(r.lines)} cells, family-wise {1 - alpha:.0%}{on}"
    )


def cmd_compare(args) -> int:
    if getattr(args, "markdown", False):
        from relia.core.cards import compare_card

        return _markdown_card(cmd_compare, args, compare_card)
    from relia.core import store
    from relia.core.report import paired_outcomes, paired_starts
    from relia.core.setup import differences
    from relia.core.stats import compare, sequential_paired

    if args.by_task and args.sequential:
        msg = "--by-task and --sequential are separate views: pick one"
        return _json_error(msg) if args.json else _input_error(msg)
    try:
        a, b = _load_pair(Path(args.a), Path(args.b))
    except (OSError, ValueError) as e:
        msg = f"can't read rows: {e}"
        return _json_error(msg) if args.json else _input_error(msg)
    empty = [f for f, rows in ((args.a, a), (args.b, b)) if not rows]
    if empty:
        msg = f"no rows in {', '.join(empty)}"
        return _json_error(msg) if args.json else _input_error(msg)
    from relia.core.demo import notices

    notes = notices([a, b])
    for note in [] if args.json else notes:
        print(note)
    if args.by_task and args.metric == "score":
        return _compare_task_scores(a, b, args, notes)
    if args.by_task:
        from relia.core.report import per_task_verdicts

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
                "completeness": _completeness(a, b),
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
    if args.metric == "score":
        return _compare_scores(a, b, args, min_share, notes)
    oa, ob, paired = paired_outcomes(a, b, args.axis, args.severity, min_share)
    clusters = paired_starts(a, b, args.axis, args.severity, min_share) if paired else None
    names = (a[0].run, b[0].run)
    if args.sequential:
        # Pair on the seeds both runs share, in seed order: the order a live run would add them.
        key = store.cell_key(args.axis, args.severity)
        from relia.core.report import seed_order_pairs

        sa, sb, total = seed_order_pairs(
            [e for e in a if e.cell == key], [e for e in b if e.cell == key]
        )
        if not sa:
            msg = "--sequential needs runs that share seeds in this cell"
            return _json_error(msg) if args.json else _input_error(msg)
        v = sequential_paired(sa, sb, names=names)
        from relia.core.report import repeat_note

        note = repeat_note(len(sa), total) if len(sa) < total else None
        if args.json:
            return _print_json({
                "run_a": names[0], "run_b": names[1], "mode": "sequential",
                "axis": args.axis, "severity": args.severity,
                "pairs_used": len(sa), "pairs_total": total, "stopped_at": v.stopped_at,
                "e_value": v.e_value, "verdict": v.decision, "sentence": v.sentence,
                "repeat_note": note, "notices": notes, "setup_differs": differences(a, b),
                "completeness": _completeness(a, b),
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

    from relia.races.race import race
    from relia.races.race_eval import eval_runner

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
    from relia.checks import preflight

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


def cmd_drift(args) -> int:
    if getattr(args, "markdown", False):
        from relia.core.cards import drift_card

        return _markdown_card(cmd_drift, args, drift_card)
    from relia.core import drift
    from relia.core.demo import notices
    from relia.core.stats import wilson

    def bad(msg: str) -> int:  # never exit 1: that is an alarm
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    if (args.baseline_rate is None) == (args.baseline is None):
        return bad("give exactly one of --baseline-rate or --baseline")
    if not 0 < args.alpha < 1:
        return bad(f"--alpha must be between 0 and 1, got {args.alpha}")
    from relia.core.importer import load_rows, run_names

    paths = [Path(args.rows)] + ([Path(args.baseline)] if args.baseline is not None else [])
    names = run_names(paths)
    try:
        rows, said = load_rows(paths[0], names[0])  # in the order written: the deployment's
    except (OSError, ValueError) as exc:
        return bad(f"can't read {args.rows}: {exc}")
    try:
        base, more = load_rows(paths[1], names[1]) if args.baseline is not None else (None, [])
    except (OSError, ValueError) as exc:
        return bad(f"can't read --baseline {args.baseline}: {exc}")
    score, score_notes = args.metric == "score", []
    if score:  # a run with no score at all can't be watched on score
        for run_rows, label in ((rows, args.rows), (base, args.baseline)):
            if run_rows and all(e.score is None for e in run_rows):
                return bad(
                    f"--metric score needs rows that record a score; {label}'s {len(run_rows)} "
                    "rows record none: watch it on --metric success"
                )
            missing = sum(e.score is None for e in run_rows or [])
            if missing:
                more.append(
                    f"{missing} of {run_rows[0].run}'s rows record no score: they count as 1 for "
                    "a success and 0 for a failure"
                )
                score_notes.append(more[-1])
    for note in said + more:
        print(f"note: {note}", file=sys.stderr)
    from relia.core.store import score as score_of

    if base is not None:
        if not base:
            return bad(f"{args.baseline} has no episodes")
        if score:
            try:
                p0 = drift.baseline_from_scores([score_of(e) for e in base])
            except ValueError as exc:
                return bad(f"{args.baseline}: {exc}; give --baseline-rate")
        else:
            p0 = drift.baseline_from(sum(e.success for e in base), len(base))
        if not 0 < p0 < 1:
            return bad(
                f"the lower end of {args.baseline}'s 95% interval is {p0:.0%}, so there is no "
                f"{'mean score' if score else 'rate'} to hold; give --baseline-rate"
            )
    else:
        p0 = args.baseline_rate
        if not 0 < p0 < 1:
            return bad(f"--baseline-rate must be strictly between 0 and 1, got {p0}")
    if score:
        vals = [score_of(e) for e in rows]
        d = drift.monitor_scores(vals, p0, args.alpha, successes=[e.success for e in rows])
    else:
        d = drift.monitor([e.success for e in rows], p0, args.alpha)
    notes = notices([rows]) if rows else []
    code = 1 if d.alarm_at is not None else 0
    if args.json:
        import json

        ci = list(wilson(d.successes, d.n)) if d.n else None
        extra = {}
        if score:
            seen = vals[: d.n]
            sci = drift.score_ci(seen)
            ci = list(sci) if sci else None
            extra = {"mean_score": d.mean}
        print(json.dumps({
            "verdict": "alarm" if code else "ok", "exit_code": code, "metric": args.metric,
            "alarm_at": d.alarm_at, "e_value": d.e_value, "threshold": 1 / args.alpha,
            "baseline": p0, "n": d.n, "successes": d.successes,
            "rate": d.successes / d.n if d.n else None, **extra, "ci": ci,
            "sentence": d.sentence, "notices": notes, "score_notes": score_notes,
        }))  # fmt: skip
        return code
    for note in notes:
        print(note)
    if base is not None:
        what = f"mean score {p0:.3f}" if score else f"{p0:.1%}"
        print(f"baseline: {what}, the lower end of the 95% interval of {len(base)} episodes")
    print(d.sentence)
    return code


def cmd_check_robot(args) -> int:
    try:
        _cameras(args.camera)  # a bad --camera is bad input, said before anything loads
        return 0 if _robot_checks(args.policy, args.camera, args.rename_map or "") else 1
    except (OSError, ValueError) as exc:
        print(f"relia: check-robot: {exc}", file=sys.stderr)
        return 2


def _resolve_calibration_arg(args) -> None:
    """--calibration may be a file, `auto` or a lerobot robot id: replace it with the file, and
    say which on stderr when it was looked up. ValueError when nothing matches."""
    from relia.checks.calibration import resolve_calibration

    if not args.calibration:
        return
    path = resolve_calibration(args.calibration)
    if str(path) != args.calibration:
        print(f"relia: calibration {args.calibration} -> {path}", file=sys.stderr)
    args.calibration = str(path)


def cmd_check_calibration(args) -> int:
    try:
        _resolve_calibration_arg(args)
        lines, ok = _calibration_check(args.calibration, args.against, args.tolerance)
    except ValueError as exc:
        print(f"relia: check-calibration: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0 if ok else 1


def cmd_guard(args) -> int:
    """Run the requested pre-run checks; start the command only when they all pass (or --force).
    Exit: the command's own code when it runs; 1 when a check blocks it; 2 for bad input."""
    import json
    import subprocess

    command = list(args.command or [])
    if command[:1] == ["--"]:
        command = command[1:]
    if args.markdown:
        if command or args.save_ref:
            print("relia: guard: --markdown prints the checks when nothing is started or saved: "
                  "drop the command or --save-ref", file=sys.stderr)  # fmt: skip
            return 2
        from relia.core.cards import guard_card

        return _markdown_card(cmd_guard, args, guard_card)

    def bad(msg: str) -> int:
        if args.json:
            return _json_error(msg)
        print(f"relia: guard: {msg}", file=sys.stderr)
        return 2

    server_opts = [f for f, v in (("--fps", args.fps), ("--chunk-size", args.chunk_size),
                                  ("--deadline-ms", args.deadline_ms),
                                  ("--server-obs", args.server_obs),
                                  ("--server-stats", args.server_stats),
                                  ("--server-wait", args.server_wait))
                   if v is not None]  # fmt: skip
    if args.server:
        from relia.checks import server_check

        try:
            args.server_settings = server_check.settings(
                args.server, args.server_n, 0, args.fps, args.chunk_size, args.deadline_ms,
                args.server_timeout, args.server_obs, prefix="server-",
                wait=args.server_wait or 0.0,
            )  # fmt: skip
            args.server_bounds = (
                _stats_bounds(args.server_stats, "--server-stats") if args.server_stats else None
            )
        except ValueError as exc:
            msg = str(exc)
            return bad(msg if msg.startswith("--") else f"--server {msg}")
    elif server_opts:
        return bad(f"{', '.join(server_opts)} set the policy-server check: add --server URL")
    try:
        _resolve_calibration_arg(args)
    except ValueError as exc:
        return bad(f"--calibration: {exc}")
    from relia.checks.guard import parse_captures

    try:
        caps = parse_captures(args.capture)
    except ValueError as exc:
        return bad(str(exc))
    args.captures = [c for c in caps if c[0]]  # named cameras
    args.capture = caps[0][1] if caps and not args.captures else None
    if args.min_fps is not None:
        if not args.min_fps > 0:
            return bad(f"--min-fps {args.min_fps:g}: give the frames per second the policy needs")
        if args.capture is None and not args.captures:
            return bad("--min-fps measures a live camera: add --capture INDEX (or NAME=SOURCE)")
    if args.sim_ref and not (args.live_image or caps):
        return bad(
            "--sim-ref keeps a simulator's render as the reference: add it, --live-image FILE "
            "(or --capture NAME=FILE per camera)"
            if args.save_ref
            else "--sim-ref changes how a camera view is compared: add the live frame "
            "(--live-image FILE or --capture INDEX) and the render (--ref-image or --ref)"
        )
    if args.captures and not (args.save_ref or args.ref):
        return bad("named cameras (--capture NAME=SOURCE) compare with a snapshot: add --ref DIR")
    if args.save_ref:
        from relia.checks.guard import save_snapshot

        if command:
            return bad("--save-ref keeps a snapshot and starts nothing: drop the command")
        if (args.ref or args.ref_image or args.calibration_ref or args.policy or args.eval_cmd
                or args.min_fps is not None):  # fmt: skip
            return bad(
                "--save-ref takes only --calibration, a frame (--live-image or --capture) and "
                "--server"
            )
        try:
            saved = save_snapshot(args)
        except ValueError as exc:
            return bad(str(exc))
        if args.json:
            print(json.dumps({"verdict": "saved", "exit_code": 0, **saved}))
            return 0
        meta = saved["snapshot"]
        print(f"guard: saved a snapshot in {saved['saved']}:")
        if "calibration_source" in meta:
            print(f"  calibration.json  copy of {meta['calibration_source']}")
        if "frame_shape" in meta:
            h, w = meta["frame_shape"][:2]
            print(f"  ref.npy  {w}x{h} frame from {meta['camera_source']}")
        for name, cam in (meta.get("cameras") or {}).items():
            h, w = cam["frame_shape"][:2]
            print(f"  {cam['file']}  {w}x{h} frame from camera {name} ({cam['source']})")
        if srv := meta.get("server"):
            keys = f", action keys {', '.join(srv['action_keys'])}" if srv["action_keys"] else ""
            print(f"  server  {srv['protocol']}, actions {srv['action_shape']}{keys}, "
                  f"p95 {srv['p95_ms']:.1f} ms")  # fmt: skip
        if args.sim_ref:  # the renders were files: each session's frame comes from the camera
            args.captures = [(n, "INDEX") for n, _ in args.captures]
            args.capture = "INDEX"
        live = (
            [x for n, src in args.captures for x in ("--capture", f"{n}={src}")]
            + ([] if "frame_shape" not in meta
               else ["--capture", str(args.capture)] if args.capture is not None
               else ["--live-image", "<a frame saved now>"])
        )  # fmt: skip
        cal = ["--calibration", str(args.calibration)] if args.calibration else []
        srv = ["--server", args.server] if args.server else []
        print("Before each session: relia guard --ref " + " ".join(
            [saved["saved"], *cal, *live, *srv, "--", "<command>"]))  # fmt: skip
        return 0
    if args.ref:
        from relia.checks.guard import use_snapshot

        try:
            use_snapshot(args)
        except ValueError as exc:
            return bad(str(exc))
    if not (args.calibration or args.ref_image or args.policy or args.eval_cmd or args.server
            or getattr(args, "view_refs", None)):  # fmt: skip
        return bad(
            "give at least one check: --calibration, --ref-image, --policy, --eval-cmd or --server"
        )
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

    from relia.sim import pose
    from relia.sim.so101_sim import SO101Sim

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

    from relia.checks.preflight import load_config, notes, parse, preflight

    if args.markdown:
        from relia.core.cards import eval_card

        try:
            env = parse(shlex.split(args.cmd)).get("env.type") or None
        except ValueError:  # an unmatched quote: the run below says so, exit 2
            env = None
        return _markdown_card(cmd_check_eval, args, lambda d, c: eval_card(d, c, env=env))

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
        noted = notes(cmd, config)
    except ValueError as exc:  # a flag value lerobot-eval would refuse too
        return bad(f"check-eval: {exc}")
    code = 1 if warnings and args.strict else 0
    if args.json:
        print(json.dumps({
            "verdict": "warnings" if warnings else "ok", "exit_code": code, "policy": path,
            "warnings": [{"issue": w.issue, "text": w.text, "line": w.line()} for w in warnings],
            "notes": [{"issue": n.issue, "text": n.text, "line": n.line()} for n in noted],
        }))  # fmt: skip
        return code
    if not warnings:
        print(
            "No known traps found in this command (checked: lerobot #5373, #5185, #4578, "
            "#4614, #5118, #5375, #5525, #5316, #5276, #5384, #5830, X-VLA control mode, "
            "LIBERO starting states)."
        )
    else:
        print(f"{len(warnings)} thing{'s' * (len(warnings) != 1)} to fix before this run counts:")
        print("\n".join(w.line() for w in warnings))
    if noted:
        print("Worth knowing (does not change this run's number, and --strict ignores it):")
        print("\n".join(n.line() for n in noted))
    return code


def cmd_import(args) -> int:
    from relia.core import store
    from relia.core.importer import import_eval

    if not Path(args.path).exists():
        print(f"Not imported: {args.path} not found")
        return 2
    out = Path(args.out) / "episodes.jsonl"
    if out.exists() and not args.append:
        print(f"{out} already has rows; pick a new --out, or --append another chunk")
        return 2
    from relia.core.importer import (
        arena_files,
        import_inspect_robots,
        is_inspect_robots_log,
        is_vla_eval,
    )

    if arena_files(Path(args.path)):
        source = "isaaclab-arena"
    elif Path(args.path).suffix.lower() == ".csv":
        source = "csv"
    elif is_vla_eval(Path(args.path)):
        source = "vla-eval"
    elif is_inspect_robots_log(Path(args.path)):
        source = "inspect-robots"
    else:
        source = "lerobot-eval"
    if source == "lerobot-eval" and not (args.policy and args.env):
        print("Not imported: lerobot-eval output needs --policy and --env")
        return 2
    try:
        if source == "csv":
            from relia.core.importer import import_csv

            eps = import_csv(
                Path(args.path),
                args.name,
                args.policy or "",
                args.env or "csv",
                args.task or "task",
            )
        elif source == "inspect-robots":
            eps = import_inspect_robots(Path(args.path), args.name, args.scorer, args.threshold)
        elif source == "isaaclab-arena":
            from relia.core.importer import import_isaaclab_arena

            eps, vla_notes = import_isaaclab_arena(Path(args.path), args.name, args.policy)
        elif source == "vla-eval":
            from relia.core.importer import import_vla_eval

            eps, vla_notes = import_vla_eval(
                Path(args.path), args.name, args.policy, args.benchmark
            )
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
    if not eps:  # every reader: an empty file is bad input, never "imported 0"
        print(f"Not imported: no episodes in {args.path}: did the run finish?")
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
    from relia.core.completeness import completeness
    from relia.core.importer import other_notes

    for warning in completeness(eps)["warnings"]:
        print(f"Warning: {warning}")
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
        )
    elif source == "isaaclab-arena":
        for note in other_notes(vla_notes, eps):
            print(f"Warning: {note}.")
        print(
            "From IsaacLab-Arena: rows pair with another run by (task, rebuild, rank, env_id, "
            "episode_in_env), which assumes both runs used the same Arena seed and number of envs; "
            "progress.overall_score is the [0, 1] score for compare --metric score."
        )
    elif source == "vla-eval":
        for note in other_notes(vla_notes, eps):
            print(f"Warning: {note}.")
        print(
            "From vla-evaluation-harness: rows pair with another run by (task, episode id); "
            "retries keep the last result and skipped episodes are left out."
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
    from relia.core import store
    from relia.core.taxonomy import classify, rule_task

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
    if getattr(args, "markdown", False):
        from relia.core.cards import rank_card

        return _markdown_card(cmd_rank, args, rank_card)
    from relia.core.demo import notices
    from relia.core.importer import load_rows, run_names
    from relia.core.rank import from_csv, from_episodes, rank

    def bad(msg: str) -> int:
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    if bool(args.policy_col) != bool(args.score_col):
        return bad("a scores CSV needs both --policy-col and --score-col")
    if args.metric == "score" and args.policy_col:
        return bad("--metric score reads each row's score; a scores CSV picks its column with "
                   "--score-col instead")  # fmt: skip
    trials, skipped, runs, score_notes = [], 0, [], []
    paths = [Path(r) for r in args.rows]
    for path, name in zip(paths, run_names(paths), strict=True):
        try:
            if path.suffix.lower() == ".csv" and args.policy_col:  # many policies in one CSV
                t, s = from_csv(
                    path, args.policy_col, args.score_col, args.group_col, args.slot_col
                )
                trials, skipped = trials + t, skipped + s
            else:  # rows, or one policy's evaluation output (a per-episode CSV included)
                rows, said = load_rows(path, name)
                for note in said:
                    print(f"note: {note}", file=sys.stderr)
                runs.append(rows)
                if args.metric == "score":
                    base = [e for e in rows if e.cell == ("baseline", 0.0)]
                    missing = sum(e.score is None for e in base)
                    if base and missing == len(base):
                        return bad(
                            f"--metric score needs rows that record a score; {name}'s "
                            f"{len(base)} rows record none: rank on --metric success"
                        )
                    if missing:
                        score_notes.append(
                            f"{missing} of {name}'s rows record no score: they count as "
                            "1 for a success and 0 for a failure"
                        )
                        print(f"note: {score_notes[-1]}", file=sys.stderr)
                trials += from_episodes(rows, args.metric)
        except (OSError, ValueError, KeyError) as exc:
            return bad(f"{path}: can't read it ({exc})")
    assumed = any(e.params.get("seed_assumed") for rows in runs for e in rows)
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
            "seeds_assumed": assumed, "metric": args.metric, "score_notes": score_notes,
        }))  # fmt: skip
        return 0
    width = max(len(p.policy) for p in r.rows)
    for note in notices(runs):
        print(note)
    if args.metric == "score":
        print("Ranked on mean score (partial credit, 0 to 1; success as 1/0 where a row has none).")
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
        "Resampled by episode order (paired): a run recorded no seeds, so this assumes every "
        "run used the same lerobot-eval --seed."
        if r.paired and assumed
        else "Resampled by shared slots (paired)."
        if r.paired
        else "Trials resampled per policy within each task; assumes they are independent "
        "(rig or day effects would widen these)."
    )
    if not r.same_groups:
        print("Policies ran different tasks: their means are not comparable.")
    if skipped:
        print(f"Skipped {skipped} rows with no score.")
    return 0


def _split_pair(spec: str) -> tuple[str, str, str]:
    """--pair NAME=SIM:REAL. With more than one colon, the split where both paths exist."""
    name, eq, rest = spec.partition("=")
    parts = rest.split(":")
    splits = [(":".join(parts[:i]), ":".join(parts[i:])) for i in range(1, len(parts))]
    if len(splits) > 1:
        splits = [s for s in splits if all(x and Path(x).exists() for x in s)]
    if not (eq and name.strip() and len(splits) == 1 and all(splits[0])):
        raise ValueError(f"--pair takes NAME=SIM:REAL (two paths that exist), got {spec!r}")
    return name.strip(), *splits[0]


def _transfer_sides(args) -> list[tuple[str, list, list]]:
    """(name, sim rows, real rows) per checkpoint; ValueError or OSError says what is wrong."""
    from relia.core.importer import load_rows, run_names

    sims, reals = args.sim or [], args.real or []
    if args.pair and (sims or reals):
        raise ValueError("give checkpoints with --pair or with --sim and --real, not both")
    if not args.pair and not sims and not reals:
        raise ValueError("transfer needs --sim and --real, or --pair NAME=SIM:REAL")
    if len(sims) != len(reals):
        raise ValueError(f"--sim and --real go together, one of each per checkpoint: got "
                         f"{len(sims)} --sim and {len(reals)} --real")  # fmt: skip
    asked = [_split_pair(p) for p in args.pair or []]
    names = [name for name, _, _ in asked]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"--pair names {', '.join(twice)} twice: each checkpoint needs its own")
    paths = [(s, r) for _, s, r in asked] or list(zip(sims, reals, strict=True))
    for s, r in paths:
        if Path(s).resolve() == Path(r).resolve():
            raise ValueError(f"sim and real are the same file: {s}")
    flat = [Path(x) for sr in paths for x in sr]
    loaded = []
    for i, (path, run) in enumerate(zip(flat, run_names(flat), strict=True)):
        eps, said = load_rows(path, run)
        for note in said:
            print(f"note: {note}", file=sys.stderr)
        if not eps:
            raise ValueError(f"no rows in {path}")
        if len(runs := sorted({e.run for e in eps})) > 1:
            raise ValueError(f"{path} holds more than one run ({', '.join(runs)}): one file per "
                             "checkpoint")  # fmt: skip
        side, other, what = (
            ("--sim", "real", "real-robot episodes") if i % 2 == 0
            else ("--real", "sim", "simulated episodes")
        )  # fmt: skip
        if any(e.env == other for e in eps):
            raise ValueError(f"{path} holds {what}, but was given as {side}: swapped?")
        loaded.append(eps)
    if not names:
        names = [eps[0].run for eps in loaded[::2]]
        if len(set(names)) < len(names):
            names = run_names([Path(s) for s in sims])
    return list(zip(names, loaded[::2], loaded[1::2], strict=True))


def cmd_transfer(args) -> int:
    if getattr(args, "markdown", False):
        from relia.core.cards import transfer_card

        return _markdown_card(cmd_transfer, args, transfer_card)
    from relia.core.transfer import lines, transfer

    try:
        report = transfer(_transfer_sides(args), args.metric)
    except (OSError, ValueError) as e:
        return _json_error(str(e)) if args.json else _input_error(str(e))
    if args.json:
        return _print_json(report)
    print("\n".join(lines(report)))
    return 0


def cmd_gate(args) -> int:
    if getattr(args, "markdown", False):
        from relia.core.cards import gate_card

        return _markdown_card(cmd_gate, args, gate_card)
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
        f"{install_hint('sim')}, or uv sync --extra sim from a checkout"
    )
    if sys.version_info >= (3, 14):
        msg += "; the simulators need Python 3.12 or 3.13 (lerobot 0.7.0 pins numpy below 2.3)"
    return msg


def _markdown_card(cmd, args, render) -> int:
    """--markdown: run the command as --json, then draw its card from that report (same exit
    code); bad input stays a plain `relia: ...` error on stderr. The token never gets through."""
    import contextlib
    import io
    import json

    from relia.checks.server_check import _scrub

    if args.json:
        print("relia: --json and --markdown are separate outputs: pick one", file=sys.stderr)
        return 2
    args.json, args.markdown = True, False
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            code = cmd(args)
    finally:  # a crash reaches main() as a plain error, not as the --json error object
        args.json = False
    try:
        payload = json.loads(buf.getvalue())
    except ValueError:
        raise RuntimeError(f"{args.cmd} printed something other than its report") from None
    if payload.get("verdict") == "error":
        print(f"relia: {_scrub(payload['error'])}", file=sys.stderr)
        return code
    print(_scrub(render(payload, code)))
    return code


def _json_error(msg: str) -> int:
    """--json: bad input or a crash, as JSON on stdout with exit 2 (never 1: that's a verdict)."""
    import json

    print(json.dumps({"verdict": "error", "exit_code": 2, "error": msg}))
    return 2


def _gate(args) -> int:
    from relia.core.gate import gate
    from relia.core.setup import differences

    sides = _gate_sides(args)
    if not 0 < args.alpha < 1:
        sides = f"--alpha is a false-fail rate between 0 and 1, got {args.alpha:g}"
    if isinstance(sides, str):
        if args.json:
            return _json_error(sides)
        print(f"relia: {sides}", file=sys.stderr)
        return 2
    main_eps, cand = sides
    metric = getattr(args, "metric", "success")
    said = []
    if metric == "score":
        for eps in (main_eps, cand):
            missing = sum(e.score is None for e in eps)
            if missing == len(eps):
                msg = (
                    f"--metric score needs rows that record a score; {eps[0].run}'s "
                    f"{len(eps)} rows records no score: gate on --metric success"
                )
                return _json_error(msg) if args.json else _input_error(msg)
            if missing:
                said.append(
                    f"{missing} of {eps[0].run}'s rows record no score: they count as 1 for a "
                    "success and 0 for a failure"
                )
    r = gate(main_eps, cand, alpha=args.alpha, metric=metric)
    if not r.cells:  # nothing measured (no shared cell): bad input, never a regression
        if args.json:
            return _json_error(r.lines[0])
        print(f"relia: {r.lines[0]}", file=sys.stderr)
        return 2
    from relia.core.demo import notices

    if args.json:
        notes = notices([main_eps, cand]) + said
        return _gate_json(r, main_eps, cand, args.alpha, notes, metric)
    for note in [*notices([main_eps, cand]), *said]:  # before the verdict: a PASS can't hide it
        print(note)
    print(_gate_head(r, cand[0].run, main_eps[0].run, args.alpha, metric))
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


def _completeness(*runs) -> list[dict]:
    """--json: for each run, the episodes that left no result."""
    from relia.core.completeness import completeness

    return [completeness(eps) for eps in runs]


def _gate_json(r, main_eps, cand, alpha: float, notes: list[str], metric="success") -> int:
    import json

    from relia.core.setup import differences

    unrecorded = [e[0].run for e in (main_eps, cand) if any(not x.setup for x in e)]
    rc = 0 if r.ok else 1
    print(json.dumps({
        "verdict": "pass" if r.ok else "fail", "exit_code": rc,
        "main": main_eps[0].run, "candidate": cand[0].run, "alpha": alpha, "metric": metric,
        "headline": _gate_head(r, cand[0].run, main_eps[0].run, alpha, metric),
        "cells": r.cells, "lines": r.lines, "notices": notes,
        "setup_unrecorded": unrecorded,
        "setup_differs": [] if unrecorded else differences(main_eps, cand),
        "completeness": _completeness(main_eps, cand),
    }, indent=1))  # fmt: skip
    return rc


def _has_rows(path: Path) -> bool:
    """A rows file, an evaluation output, or a folder holding either."""
    if path.is_dir():
        from relia.core.importer import arena_files

        return any((path / n).exists() for n in ("episodes.jsonl", "eval_info.json")) or bool(
            arena_files(path)
        )
    return path.exists()


def _load_pair(a: Path, b: Path):
    """Two runs' rows for compare: relia rows or evaluation outputs, distinct names, notes on
    stderr (never on stdout, which may be JSON)."""
    from relia.core.importer import load_rows, run_names

    na, nb = run_names([a, b])
    (ra, sa), (rb, sb) = load_rows(a, na), load_rows(b, nb)
    for note in sa + sb:
        print(f"note: {note}", file=sys.stderr)
    return ra, rb


def _gate_sides(args):
    """Each side's rows, or why they can't be gated. Two paths, or `--main`/`--candidate` with one
    file per stress cell: each side's files must hold one run, and no cell and seed twice."""
    from relia.core.importer import run_names
    from relia.core.report import load_runs

    flags = args.main_files or args.candidate_files
    if flags and (args.main or args.candidate):
        return "give the two runs either as two paths or with --main and --candidate, not both"
    if flags and not (args.main_files and args.candidate_files):
        return "--main and --candidate both need at least one file"
    if not flags and not (args.main and args.candidate):
        return "gate needs the current and the candidate run"
    every = [
        Path(f)
        for f in (args.main_files or [args.main]) + (args.candidate_files or [args.candidate])
    ]
    names = dict(zip(every, run_names(every), strict=True))  # named with both sides in view
    picked = []
    for name, files in (
        ("main", args.main_files or [args.main]),
        ("candidate", args.candidate_files or [args.candidate]),
    ):
        # a typo, or a folder whose rows were never written, is bad input, not a regression
        missing = [f for f in files if not _has_rows(Path(f))]
        if missing:
            return (
                f"no rows at {', '.join(missing)} ({name}): "
                "no such file, or a folder with no episodes.jsonl, eval_info.json or "
                "episode_results*.jsonl"
            )
        notes: list[str] = []
        try:
            runs, _ = load_runs([Path(f) for f in files], combine=True, notes=notes, names=names)
        except (OSError, ValueError) as e:
            return str(e)
        for note in notes:
            print(f"note: {note}", file=sys.stderr)
        if not runs:
            return f"no rows in the {name} files"
        if len(runs) > 1:
            names = ", ".join(sorted({eps[0].run for eps in runs.values()}))
            return f"the {name} files hold more than one run ({names}); gate one run per side"
        picked.append(next(iter(runs.values())))
    return picked[0], picked[1]


def cmd_race_real(args) -> int:
    import random

    from relia.races import real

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
    from relia.core import setup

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
    from relia.robot.lerobot_robot import LerobotRobot

    if args.robot == "so101" and not args.port:
        raise SystemExit("relia: --robot so101 needs --port (find it with lerobot-find-port)")
    if (
        args.robot == "so101"
        and not _robot_checks([args.a, args.b], args.camera)
        and not args.force
    ):
        raise SystemExit("relia: fix the above before the arm moves, or pass --force")
    if args.robot == "so101-sim":
        from relia.sim.so101_sim import SO101Sim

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

    from relia.core.axes import axis_name

    try:
        return axis_name(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _compare_axis(spec: str) -> str:
    """compare --axis: relia's own axes in their stored order, or any other name as written
    (imported CSV rows keep their own axis names, e.g. lighting)."""
    import argparse

    from relia.core.axes import axis_name

    spec = spec.strip()
    if not spec:
        raise argparse.ArgumentTypeError("--axis needs a name")
    try:
        return axis_name(spec)
    except ValueError:
        return spec


def cmd_pick(args) -> int:
    from relia.races.pick import clean_only_note, pick
    from relia.sim.run import load, run_cell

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
    from relia.core import setup
    from relia.races import real
    from relia.robot.lerobot_robot import LerobotRobot
    from relia.sim.clips import wanted
    from relia.sim.perturb import StressedRobot
    from relia.sim.so101_sim import SO101Sim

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
    from relia.core import setup
    from relia.races import real
    from relia.sim import pose
    from relia.sim.scripted import Replay, replay
    from relia.sim.so101_sim import SO101Sim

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

    try:
        version = json.loads((Path(root) / "meta/info.json").read_text())["codebase_version"]
        major = int(str(version).lstrip("v").split(".")[0])
    except (OSError, ValueError, KeyError, TypeError):
        return  # no readable version: lerobot decides
    if major >= 3:
        return
    msg = f"relia: {root}: a LeRobot {version} dataset; the installed lerobot reads v3.0"
    if str(version).lstrip("v").startswith("2.1"):
        from relia.checks.dataset_stats import convert_command

        named = repo_id if repo_id and repo_id != "local/dataset" else None  # the default
        msg += "; convert it with: " + convert_command(named, root)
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
    return _checked_cameras(LeRobotDataset, args)[0]


def _checked_cameras(LeRobotDataset, args) -> list:
    """(camera key, demo check) for --camera, or for every camera with --camera all. The
    dataset is opened and its actions read once; each camera's first frames find their own
    look-alikes, so a joint's share can differ by camera."""
    import numpy as np

    from relia.checks import demos as demos_mod

    ds = _open_dataset(LeRobotDataset, args)
    if args.camera == "all":
        keys = sorted(k for k in ds.meta.features if k.startswith("observation.images."))
        if not keys:
            raise SystemExit(
                f"relia: {args.root}: no cameras in this dataset (observation.images.*)"
            )
    else:
        keys = [_camera_key(ds, args.camera)]
    actions = np.asarray(ds.hf_dataset["action"], dtype=np.float32)
    names = demos_mod.action_names(ds.meta.features["action"].get("names"), actions.shape[1])
    spans = [
        (ds.meta.episodes[e]["dataset_from_index"], ds.meta.episodes[e]["dataset_to_index"])
        for e in range(ds.meta.total_episodes)
    ]
    args.meta_root = getattr(ds, "root", None)  # for the metadata audit (_demo_metadata)
    out = []
    for key in keys:
        demos = [demos_mod.Demo(ds[lo][key].numpy(), actions[lo:hi]) for lo, hi in spans]
        out.append((key, demos_mod.check(demos, names)))
    return out


def _check_demo_stats(args, bad_input) -> int:
    """--stats-only: the normalization stats only (LeRobot meta/info.json + meta/stats.json,
    OpenPI norm_stats.json, or GR00T meta/stats.json + meta/modality.json); no lerobot, no torch."""
    import json

    from relia.checks import dataset_stats

    if args.compare:
        return bad_input("--stats-only checks one dataset; drop --compare")
    if getattr(args, "more", None):
        return _check_demo_stats_batch([args.root, *args.more], args, bad_input)
    try:
        fmt, found = dataset_stats.audit_path(args.root)
    except ValueError as exc:
        return bad_input(str(exc))
    except OSError as exc:  # the Hub: offline, a 404 for a private or missing dataset
        return bad_input(f"{args.root}: could not fetch its metadata: {exc}")
    code = 1 if found else 0
    if args.json:
        print(json.dumps({"dataset": args.root, "format": fmt, "verdict": "traps" if found
                          else "ok", "exit_code": code, "findings": found}, indent=2))  # fmt: skip
        return code
    print(dataset_stats.sentence(found, stats_only=True, fmt=fmt))
    for f in found:
        print(f"- {f['text']}")
    return code


def _check_demo_stats_batch(roots: list[str], args, bad_input) -> int:
    """--stats-only on several datasets (a training mixture): one summary for all of them.
    Every input is read first: one that can't be read exits 2, never counted as clean."""
    import json

    from relia.checks import dataset_stats

    done, errors = [], []
    for root in roots:
        try:
            fmt, found = dataset_stats.audit_path(root)
        except ValueError as exc:
            errors.append(str(exc) if str(exc).startswith(root) else f"{root}: {exc}")
            continue
        except OSError as exc:
            errors.append(f"{root}: could not fetch its metadata: {exc}")
            continue
        done.append({"dataset": root, "format": fmt, "verdict": "traps" if found else "ok",
                     "findings": found})  # fmt: skip
    if errors:
        return bad_input("; ".join(errors))
    total = sum(len(d["findings"]) for d in done)
    code = 1 if total else 0
    if args.json:
        print(json.dumps({"datasets": done, "findings_total": total, "verdict": "traps" if code
                          else "ok", "exit_code": code}, indent=2))  # fmt: skip
        return code
    for d in done:
        print(f"{d['dataset']}: {dataset_stats.sentence(d['findings'], fmt=d['format'])}")
        for f in d["findings"]:
            print(f"- {f['text']}")
    flagged = sum(1 for d in done if d["findings"])
    print(f"{len(done)} datasets: {flagged} with problems ({total} in all), "
          f"{len(done) - flagged} clean. The demos themselves were not loaded.")  # fmt: skip
    return code


def _demo_videos(root) -> dict:
    """The video length check of the folder lerobot opened, or why there is none."""
    from relia.checks import video_check

    if root is None:
        return video_check.not_checked("no local folder to read")
    try:
        return video_check.check(root)
    except ValueError as exc:
        return video_check.not_checked(str(exc))


def _print_videos(d: dict) -> None:
    head, *rest = d["text"]
    print(head)
    for x in rest:
        print(f"- {x}")


def _videos_only(args, bad_input, refusal: str | None = None) -> int:
    """--videos-only: each episode's video length against its rows, for a local folder. REFUSAL is
    why the demos can't be checked (a full run on a format lerobot can't open)."""
    import json

    from relia.checks import video_check

    try:
        d = video_check.check(args.root)
    except ValueError as exc:
        return bad_input(refusal or f"{args.root}: {exc}")
    code = 1 if video_check.failed(d) else 0
    if refusal and not code:
        return bad_input(refusal)
    if args.json:
        print(json.dumps({"dataset": args.root, "video_check": d, "not_checked": refusal,
                          "exit_code": code}, indent=2))  # fmt: skip
        return code
    _print_videos(d)
    if refusal:
        print("Fix the videos before converting: the converter keeps them as they are. The demos "
              f"themselves were not checked: {refusal}")  # fmt: skip
    return code


def _demo_metadata(args) -> list[dict] | None:
    """Full check-demos: the --stats-only audit of the folder lerobot opened (a local folder or
    its Hub cache), or None when it has no meta/info.json and meta/stats.json to read."""
    from relia.checks import dataset_stats

    root = getattr(args, "meta_root", None)
    if root is None or not all(
        (Path(root) / "meta" / f).is_file() for f in ("info.json", "stats.json")
    ):
        return None
    try:  # a GR00T dataset (meta/modality.json) is audited as GR00T: no image stats expected
        return dataset_stats.audit_path(str(root))[1]
    except ValueError:  # unreadable metadata: lerobot opened the dataset, so say not checked
        return None


def _print_metadata(found: list[dict] | None) -> None:
    from relia.checks import dataset_stats

    if found is None:
        print("Metadata: not checked (no meta/info.json and meta/stats.json to read).")
        return
    print(dataset_stats.sentence(found))
    for f in found:
        print(f"- {f['text']}")


def _stats_bounds(path: str, flag: str) -> dict:
    """The training action range from a stats file or dataset; ValueError (exit 2) if unusable."""
    from relia.checks.dataset_stats import action_bounds

    try:
        return action_bounds(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{flag} {path}: no usable action stats: {exc}") from None


def cmd_check_server(args) -> int:
    """Probe a remote policy server: latency vs the action-chunk deadline, broken outputs."""
    import json

    if args.markdown:
        from relia.core.cards import server_card

        return _markdown_card(cmd_check_server, args, server_card)

    from relia.checks import server_check

    def bad(msg: str) -> int:  # exit 2, never 1: 1 means the server failed a check
        if args.json:
            return _json_error(msg)
        print(f"relia: {msg}", file=sys.stderr)
        return 2

    n = 10 if args.n is None else args.n
    try:
        deadline, obs = server_check.settings(
            args.url, n, args.warmup, args.fps, args.chunk_size, args.deadline_ms,
            args.timeout, args.obs, wait=args.wait,
        )  # fmt: skip
        bounds = _stats_bounds(args.stats, "--stats") if args.stats else None
        if args.stats_margin < 0:
            raise ValueError("--stats-margin must be 0 or more")
        if isinstance(obs, list) and args.n is not None:
            raise ValueError("--n doesn't go with a list of observations: each is sent once")
        from relia.checks.server_load import MAX_CLIENTS

        if not 1 <= args.concurrency <= MAX_CLIENTS:
            raise ValueError(f"--concurrency must be 1 to {MAX_CLIENTS} clients")
        if args.stagger_ms is not None:
            if args.concurrency == 1:
                raise ValueError("--stagger-ms spaces several clients: add --concurrency N")
            if not 0 <= args.stagger_ms <= args.timeout * 1000:
                raise ValueError("--stagger-ms must be 0 or more, and under --timeout")
        if args.max_boundary_jump is not None:
            if not args.max_boundary_jump > 0:
                raise ValueError("--max-boundary-jump must be above 0")
            if not isinstance(obs, list):
                raise ValueError(f"--max-boundary-jump: {server_check.ONE_OBS} (--obs FILE)")
    except ValueError as exc:
        return bad(str(exc))
    try:
        rep = server_check.run(
            args.url, n=n, warmup=args.warmup, obs=obs, timeout=args.timeout,
            deadline_ms=deadline, sensitivity=not args.no_sensitivity, bounds=bounds,
            margin=args.stats_margin, wait=args.wait, fps=args.fps, chunk_size=args.chunk_size,
            max_jump=args.max_boundary_jump, clients=args.concurrency,
            stagger_ms=args.stagger_ms or 0.0,
        )  # fmt: skip
    except server_check.ServerError as exc:
        return bad(server_check.failure(args.url, exc, obs))
    code = 0 if rep["verdict"] == "ok" else 1
    if args.json:
        print(json.dumps({**rep, "exit_code": code}, indent=2))
        return code
    print("\n".join(server_check.lines(rep)))
    return code


def cmd_check_demos(args) -> int:
    import contextlib
    import json

    if args.markdown:
        from relia.core.cards import demos_card

        return _markdown_card(cmd_check_demos, args, demos_card)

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

    if getattr(args, "more", None) and not args.stats_only:
        return bad_input(
            "several datasets need --stats-only (the demos themselves are checked one dataset "
            "at a time)"
        )
    if args.videos_only:
        if args.stats_only:
            return bad_input("--stats-only and --videos-only are separate checks: pick one")
        if args.compare:
            return bad_input("--videos-only checks one dataset; drop --compare")
        if not Path(args.root).is_dir():
            return bad_input(f"{args.root}: --videos-only reads a local folder")
        return _videos_only(args, bad_input)
    if args.stats_only:
        return _check_demo_stats(args, bad_input)
    if Path(args.root).exists() and not args.compare:
        try:
            _refuse_old_format(args.root, args.repo_id)
        except SystemExit as e:  # lerobot can't open it, but its videos can still be measured
            return _videos_only(args, bad_input, why(e, args.root))
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return bad_input(
            "check-demos reads LeRobot datasets: "
            + _missing_extra("lerobot")
            + f"; without it, relia check-demos {args.root} --stats-only still checks the "
            "dataset's metadata (near-zero std, missing stats)"
        )

    from relia.checks.demos import (
        EPISODES_NOTE,
        changes,
        compare,
        joint_table,
        range_shifts,
        to_dict,
    )
    from relia.checks.video_check import failed

    def checked(a):  # with --json, whatever a library prints goes to stderr, not into the JSON
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            return _checked_demos(LeRobotDataset, a)

    bad = (ValueError, OSError, KeyError, SystemExit)  # a bad path, camera or dataset
    if args.camera == "all":
        return _check_all_cameras(args, LeRobotDataset, bad_input, why, bad)
    try:
        key, r = checked(args)
    except (Exception, SystemExit) as e:
        if not isinstance(e, bad) and not _is_format_error(e):
            raise
        return bad_input(why(e, args.root))
    meta, videos = _demo_metadata(args), _demo_videos(getattr(args, "meta_root", None))
    code = 1 if r.contradictory or r.ends_moving >= 0.5 or meta or failed(videos) else 0
    if not args.json:
        print(f"{r.n} demos, camera {key.split('.')[-1]}. {r.sentence}")
        print(joint_table(r))
        _print_metadata(meta)
        _print_videos(videos)
    if not args.compare:
        if args.json:
            print(json.dumps({"dataset": args.root, "camera": key, **to_dict(r),
                              "metadata_findings": meta, "video_check": videos,
                              "exit_code": code}, indent=2))  # fmt: skip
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
    meta_b, videos_b = _demo_metadata(other), _demo_videos(getattr(other, "meta_root", None))
    code = 1 if code or meta_b or failed(videos_b) else 0
    if args.json:
        a = {"dataset": args.root, "camera": key, **to_dict(r), "metadata_findings": meta,
             "video_check": videos}  # fmt: skip
        b = {"dataset": args.compare, "camera": key_b, **to_dict(rb), "metadata_findings": meta_b,
             "video_check": videos_b}  # fmt: skip
        print(
            json.dumps(
                {"a": a, "b": b, "changes": rows, "range_shifts": range_shifts(r, rb)}, indent=2
            )
        )
    else:
        said = EPISODES_NOTE in r.sentence  # the note once, not after each dataset
        sentence_b = rb.sentence.replace(" " + EPISODES_NOTE, "") if said else rb.sentence
        print(f"{args.compare}: {rb.n} demos, camera {key_b.split('.')[-1]}. {sentence_b}")
        _print_metadata(meta_b)
        _print_videos(videos_b)
        print(compare(r, rb, (args.root, args.compare)))
    return code


def _check_all_cameras(args, LeRobotDataset, bad_input, why, bad) -> int:
    """check-demos --camera all: every camera of one dataset; exit 1 when any camera finds
    contradictions, half the demos cut off, or the metadata has a trap."""
    import contextlib
    import json

    from relia.checks.demos import EPISODES_NOTE, joint_table, to_dict
    from relia.checks.video_check import failed

    if args.compare:
        return bad_input("--camera all checks one dataset; --compare takes one camera")
    try:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            results = _checked_cameras(LeRobotDataset, args)
    except (Exception, SystemExit) as e:
        if not isinstance(e, bad) and not _is_format_error(e):
            raise
        return bad_input(why(e, args.root))
    meta, videos = _demo_metadata(args), _demo_videos(getattr(args, "meta_root", None))
    flagged = [k for k, r in results if r.contradictory or r.ends_moving >= 0.5]
    code = 1 if flagged or meta or failed(videos) else 0
    if args.json:
        cams = [{"camera": k, **to_dict(r)} for k, r in results]
        print(json.dumps({"dataset": args.root, "cameras": cams, "flagged_cameras": flagged,
                          "metadata_findings": meta, "video_check": videos,
                          "exit_code": code}, indent=2))  # fmt: skip
        return code
    for i, (k, r) in enumerate(results):
        sentence = r.sentence.replace(" " + EPISODES_NOTE, "") if i else r.sentence
        print(f"{r.n} demos, camera {k.split('.')[-1]}. {sentence}")
        print(joint_table(r))  # each camera finds its own look-alikes
    _print_metadata(meta)
    _print_videos(videos)
    return code


def _reference_view(ds, key: str, episodes: int):
    """The training view: the typical first frame of up to `episodes` demos (HxWx3 uint8),
    and those first frames (to tell whether a live view is the same scene at all)."""
    import numpy as np

    from relia.checks.view_check import reference_frame

    n = min(episodes, ds.meta.total_episodes)
    frames = []
    for e in range(n):
        img = ds[ds.meta.episodes[e]["dataset_from_index"]][key].numpy()  # CxHxW, 0-1
        frames.append((np.moveaxis(img, 0, -1) * 255).round().astype(np.uint8))
    return reference_frame(frames), frames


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
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = _open_dataset(LeRobotDataset, args)
    key = _camera_key(ds, args.camera)
    ref, frames = _reference_view(ds, key, args.episodes)
    if args.sim_ref:
        return _check_sim_view(args, key.split(".")[-1], frames)
    if args.capture is not None:
        live = _grab_frame_or_exit(str(args.capture), (ref.shape[1], ref.shape[0]))
    else:
        from relia.checks.camera import read_frame

        live = read_frame(args.image)
    _, warnings = _measure_view(key.split(".")[-1], live, ref, frames)
    return 1 if warnings else 0


def _check_sim_view(args, cam: str, frames) -> int:
    """check-view --sim-ref: the dataset was recorded in a simulator, so only structure counts."""
    from relia.checks.guard import _frozen, _grab
    from relia.checks.sim_view import compare_with_sim

    h, w = frames[0].shape[:2]
    source = str(args.capture) if args.capture is not None else args.image
    if args.capture is None:
        from relia.checks.camera import read_frame

        live, stream = read_frame(source), None
    else:
        live, stream = _grab(source, (w, h))
    ok, lines = compare_with_sim(live, frames)
    print(f"{cam} vs the first frame of {len(frames)} simulated episodes:")
    print("\n".join(lines))
    if frozen := _frozen(stream):
        print(frozen)
    return 0 if ok and not frozen else 1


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

    from relia.checks.demos import action_names
    from relia.core.envelope import bounds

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

    from relia.checks.demos import action_names
    from relia.core.envelope import start_bounds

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
    from relia.checks import preflight
    from relia.checks.robot_check import check_task_prompt
    from relia.core.check import LANGUAGE_POLICIES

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
    from relia.sim.so101_demo import record_dataset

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
    from relia.races.race import race
    from relia.sim.run import load, run_cell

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

    from relia.core import setup, store
    from relia.races.verify import verify
    from relia.sim.run import load, run_cell

    eps = store.read(Path(args.rows))
    first = eps[0]
    source = (first.setup or {}).get("source")
    if source:
        print(f"These rows were imported from {source}; rerun it there to check them.")
        return 2
    if (first.setup or {}).get("robot") == "so101-sim":
        return _verify_so101_sim(args, eps)
    from relia.core.axes import ENVS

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

    from relia.core import setup
    from relia.races import real
    from relia.races.verify import verify
    from relia.robot.lerobot_robot import LerobotRobot
    from relia.sim.so101_sim import SO101Sim

    made = eps[0].setup or {}
    from relia.sim import scripted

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
    from relia.sim.perturb import StressedRobot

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
    from relia.core import setup
    from relia.races import real
    from relia.races.verify import verify
    from relia.sim.scripted import Replay
    from relia.sim.so101_sim import SO101Sim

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

    from relia.core.axes import AXES
    from relia.core.check import advice, estimate
    from relia.sim.run import load, run_cell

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
    from relia.core import review

    run_dir = review.run_dir_of(args.run)
    srv = review.make_server(run_dir, port=args.port, per_label=args.per_label)
    print(f"Review {run_dir} at http://127.0.0.1:{srv.server_address[1]}  (Ctrl-C to stop)",
          flush=True)  # fmt: skip
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


ROWS_HELP = (
    "rows: episodes.jsonl or its folder, or an evaluation output (lerobot-eval folder or "
    "eval_info.json, inspect-robots log, vla-evaluation-harness .sqlite or *_aggregate.json, CSV)"
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="relia", usage="relia [-h] [--version] <command> ...", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    from relia import __version__

    p.add_argument("--version", action="version", version=f"relia {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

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

    rep = sub.add_parser(
        "report", help="one or more runs as one HTML report, Markdown card or JSON bundle"
    )
    rep.add_argument("runs", nargs="+", help=ROWS_HELP)
    rep.add_argument("--out", help="HTML file to write (with --markdown: the card's file)")
    rep.add_argument(
        "--markdown", action="store_true", help="a paste-ready Markdown card instead of HTML"
    )
    rep.add_argument(
        "--json", action="store_true",
        help="the report as one JSON bundle (rates, intervals, breaks, labels, reviews, "
        "verdicts, input hashes, what was not checked) on stdout, or to --out",
    )  # fmt: skip
    rep.add_argument(
        "--combine",
        action="store_true",
        help="read files holding the same run and task (one per stress cell) as one run",
    )
    rep.add_argument(
        "--metric", choices=("success", "score"), default="success",
        help="score: mean partial credit in [0, 1] with 95%% intervals and score verdicts "
        "between runs (as compare and gate --metric score); curves stay success rates",
    )  # fmt: skip
    rep.add_argument("--title", default="Reliability report")
    rep.add_argument("--published", nargs="*", default=[], help="model-card rates, e.g. act=0.83")
    rep.set_defaults(fn=cmd_report)

    dm = sub.add_parser("demo", help="synthetic runs and a report in seconds (no GPU, no torch)")
    dm.add_argument("--out", default="relia-demo", help="folder for the demo rows and report")
    dm.set_defaults(fn=cmd_demo)

    c = sub.add_parser("compare", help="is B better than A? (paired on shared seeds)")
    c.add_argument("a", help=ROWS_HELP)
    c.add_argument("b", help="the other run, read the same way")
    c.add_argument("--axis", default="baseline", type=_compare_axis)
    c.add_argument("--severity", type=float, default=0.0)
    c.add_argument(
        "--sequential", action="store_true",
        help="anytime-valid test in seed order: where it would have stopped",
    )  # fmt: skip
    c.add_argument("--by-task", action="store_true", help="a paired verdict per task of a suite, "
                   "on success or --metric score")  # fmt: skip
    c.add_argument(
        "--metric", choices=("success", "score"), default="success",
        help="score: compare mean partial credit in [0, 1] (each row's score; success as 1/0 "
        "where none was recorded), with --by-task or --sequential too",
    )  # fmt: skip
    c.add_argument(
        "--shared", action="store_true", help="pair on the seeds both runs share, however few"
    )
    c.add_argument(
        "--json", action="store_true",
        help="print the verdict as JSON (bad input: an error object, exit 2)",
    )  # fmt: skip
    c.add_argument(
        "--markdown", action="store_true",
        help="a paste-ready Markdown card (for a PR, an issue or a model card) instead",
    )  # fmt: skip
    c.set_defaults(fn=cmd_compare)

    g = sub.add_parser("gate", help="CI check: exit 1 if the candidate clearly regresses")
    g.add_argument("main", nargs="?", help="the current policy's rows or evaluation output")
    g.add_argument("candidate", nargs="?", help="the candidate's rows or evaluation output")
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
        "--metric", choices=("success", "score"), default="success",
        help="score: gate on mean partial credit in [0, 1] (each row's score; success as 1/0 "
        "where a row recorded none; a side with no score at all is an error)",
    )  # fmt: skip
    g.add_argument(
        "--json", action="store_true",
        help="print the verdict as JSON; exit codes stay 0 pass, 1 regression, 2 error",
    )  # fmt: skip
    g.add_argument(
        "--markdown", action="store_true",
        help="the verdict as a paste-ready Markdown card (for a merge request in any CI or an "
        "issue); same exit codes",
    )  # fmt: skip
    g.set_defaults(fn=cmd_gate)

    rk = sub.add_parser("rank", help="rank 3+ policies: rank ranges, and which gaps are real")
    rk.add_argument(
        "rows",
        nargs="+",
        help="one per policy: rows or an evaluation output (as compare); or a "
        "scores CSV with --policy-col and --score-col",
    )
    rk.add_argument("--policy-col", action="append", help="CSV: policy column (repeat to join)")
    rk.add_argument("--score-col", help="CSV: score column, 0 to 1 or true/false")
    rk.add_argument("--group-col", help="CSV: task column; trials resample within it")
    rk.add_argument("--slot-col", help="CSV: column pairing trials across policies (seed)")
    rk.add_argument("--seed", type=int, default=0, help="resampling seed")
    rk.add_argument(
        "--metric", choices=("success", "score"), default="success",
        help="score: rank on mean partial credit in [0, 1] (each row's score; success as 1/0 "
        "where a row recorded none; a policy with no score at all is an error)",
    )  # fmt: skip
    rk.add_argument("--json", action="store_true", help="the ranking as JSON (errors too, exit 2)")
    rk.add_argument(
        "--markdown", action="store_true",
        help="the ranking as a paste-ready Markdown table (for a PR, an issue or a model card)",
    )  # fmt: skip
    rk.set_defaults(fn=cmd_rank)

    tr = sub.add_parser(
        "transfer", help="sim vs real robot: each checkpoint's gap, and does sim's ranking hold?"
    )
    tr.add_argument(
        "--pair", action="append", metavar="NAME=SIM:REAL",
        help="one checkpoint: its sim and its real-robot results (rows or an evaluation output, "
        "as compare); repeat it to check sim's ranking of 2 or more",
    )  # fmt: skip
    tr.add_argument("--sim", action="append", help="a checkpoint's sim results, with --real")
    tr.add_argument(
        "--real", action="append",
        help="the same checkpoint's real-robot results (repeat both, in the same order)",
    )  # fmt: skip
    tr.add_argument(
        "--metric", choices=("success", "score"), default="success",
        help="score: mean partial credit in [0, 1] (each row's score; success as 1/0 where a row "
        "recorded none; a side with no score at all is an error)",
    )  # fmt: skip
    tr.add_argument("--json", action="store_true", help="the report as JSON (errors too, exit 2)")
    tr.add_argument(
        "--markdown", action="store_true",
        help="a paste-ready Sim-to-Real Transfer Card (for a PR, a model card or release notes)",
    )  # fmt: skip
    tr.set_defaults(fn=cmd_transfer)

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
        "check-demos",
        help="before training: bad demos; --stats-only: LeRobot, OpenPI or GR00T stats, no GPU; "
        "--videos-only: videos against rows",
    )
    cd.add_argument("root", help="a LeRobot dataset folder, or a Hub dataset id (owner/name)")
    cd.add_argument(
        "more",
        nargs="*",
        metavar="DATASET",
        help="with --stats-only: more datasets (a training mixture), one summary for all",
    )
    cd.add_argument("--repo-id", default="local/dataset", help="a local folder's repo id")
    cd.add_argument(
        "--camera",
        help="camera whose first frame compares scenes (default: front, or the only one); "
        "all: check every camera in one run",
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
        help="only the normalization stats: near-zero std, features without stats, broken "
        "stats (no lerobot or torch needed). Also reads an OpenPI norm_stats.json and an "
        "Isaac-GR00T meta/stats.json + meta/modality.json",
    )
    cd.add_argument(
        "--videos-only",
        action="store_true",
        help="only the video lengths of a local folder, LeRobot v2.1 or v3.0: finds episodes "
        "whose video is longer or shorter than their rows (needs ffprobe or OpenCV; no lerobot)",
    )
    cd.add_argument(
        "--json", action="store_true", help="print the check as JSON (episode indices included)"
    )
    cd.add_argument(
        "--markdown",
        action="store_true",
        help="a paste-ready Markdown card (PR, issue, Hub card) instead of text",
    )
    cd.set_defaults(fn=cmd_check_demos)

    cs = sub.add_parser(
        "check-server",
        help="before a session: does a policy server meet the chunk deadline with sane actions? "
        "--obs LIST: jumps between chunks",
    )
    cs.add_argument(
        "url",
        help="http(s)://host:port/path (POST a JSON observation, reply with actions), "
        "ws(s)://host:port (OpenPI's websocket policy server) or zmq://host:port (Isaac-GR00T's "
        "policy server); ws and zmq need the [server] extra",
    )
    cs.add_argument("--n", type=int, help="timed calls (default 10)")
    cs.add_argument("--warmup", type=int, default=2, help="untimed calls first (default 2)")
    cs.add_argument(
        "--fps", type=float,
        help="control rate; the deadline is chunk size / fps (without --chunk-size, the chunk "
        "horizon in the server's reply)",
    )  # fmt: skip
    cs.add_argument("--chunk-size", type=int, help="actions per chunk the robot plays (with --fps)")
    cs.add_argument(
        "--deadline-ms", type=float, help="round-trip budget in ms (instead of --fps/--chunk-size)"
    )
    cs.add_argument(
        "--obs",
        metavar="FILE",
        help="one real observation as JSON (lists become arrays; 0..255 integers in 3+ dims are "
        "images); without it relia sends a small synthetic one. Each call nudges its numbers. Or a "
        "list of consecutive observations from one episode, spaced by the actions the robot plays "
        "per chunk: each is sent once, unchanged, and the jumps between chunks are measured",
    )
    cs.add_argument(
        "--concurrency",
        type=int,
        default=1,
        metavar="N",
        help="after the calls from one client, let N clients ask at once, as several robots on one "
        "server do: late replies, errors, and replies that belong to another request (default 1)",
    )
    cs.add_argument(
        "--stagger-ms",
        type=float,
        metavar="MS",
        help="--concurrency: each client sends this long after the one before (default: together)",
    )
    cs.add_argument(
        "--max-boundary-jump",
        type=float,
        metavar="RATIO",
        help="with a list in --obs: fail when an action jumps from one chunk to the next by more "
        "than RATIO times its usual step inside a chunk (p95). No default: a trained ACT policy "
        "that works jumped 10 times in its median episode, so compare with a checkpoint you trust",
    )
    cs.add_argument("--timeout", type=float, default=10.0, help="seconds per call (default 10)")
    cs.add_argument(
        "--wait",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="keep trying this long while nothing answers yet (a server loading its weights); "
        "not counted in the latency; an answer such as HTTP 401 or 400 fails at once (default 0)",
    )
    cs.add_argument(
        "--no-sensitivity",
        action="store_true",
        help="don't fail when every input gets the same actions",
    )
    cs.add_argument(
        "--stats",
        metavar="PATH",
        help="the training data's action stats: a LeRobot dataset (folder or owner/name), an "
        "OpenPI norm_stats.json or a GR00T dataset (stats.json + modality.json); fails when "
        "the action width differs or actions fall far outside the training range",
    )
    cs.add_argument(
        "--stats-margin",
        type=float,
        default=0.25,
        help="--stats: how far past the training range still passes, as a share of each "
        "dimension's span (default 0.25)",
    )
    cs.add_argument("--json", action="store_true", help="print the check as JSON")
    cs.add_argument(
        "--markdown",
        action="store_true",
        help="a paste-ready Markdown card (PR, issue, Hub card) instead of text",
    )
    cs.set_defaults(fn=cmd_check_server)

    cv = sub.add_parser(
        "check-view",
        help="before a session: has the camera or light moved since training? "
        "--sim-ref: against a simulated dataset",
    )
    cv.add_argument("root", help="the policy's training dataset: a folder or a Hub id (owner/name)")
    cv.add_argument("--repo-id", default="local/dataset", help="a local folder's repo id")
    cv.add_argument("--camera", help="dataset camera to compare (default: front, or the only one)")
    live = cv.add_mutually_exclusive_group(required=True)
    live.add_argument("--image", help="a live frame saved as an image, arm at rest")
    live.add_argument(
        "--capture", help="OpenCV camera index, device path or video file to grab a live frame from"
    )
    cv.add_argument("--episodes", type=int, default=20, help="training episodes to compare with")
    cv.add_argument(
        "--sim-ref",
        action="store_true",
        help="the dataset was recorded in a simulator: compare only where things are (shift, "
        "tilt, zoom), not brightness, colour or texture",
    )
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
        "drift",
        help="after deployment: alarm when the success rate (or --metric score) drops below its "
        "baseline",
    )
    dr.add_argument("rows", help="deployed episodes, in order: rows or an evaluation output")
    dr.add_argument("--baseline-rate", type=float, help="success rate to hold, e.g. 0.85")
    dr.add_argument("--baseline", help="earlier run whose 95%% lower bound is the baseline")
    dr.add_argument("--alpha", type=float, default=0.05)
    dr.add_argument(
        "--metric", choices=("success", "score"), default="success",
        help="success (default) or score: watch mean partial credit in [0, 1] (each row's score, "
        "such as IsaacLab-Arena's progress.overall_score; success as 1/0 where a row recorded "
        "none; --baseline-rate is then a mean score)",
    )  # fmt: skip
    dr.add_argument("--json", action="store_true", help="verdict as JSON (errors too, exit 2)")
    dr.add_argument(
        "--markdown", action="store_true",
        help="the verdict as a paste-ready Markdown card (for an issue or a deployment log); "
        "same exit codes",
    )  # fmt: skip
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
        help="SO-101: are the joint zeros where the simulator's are? --against, any arm: moved "
        "since the demos were recorded?",
    )
    cc.add_argument(
        "calibration",
        help="lerobot calibration JSON (e.g. ~/.cache/huggingface/lerobot/calibration/robots/"
        "so_follower/<id>.json), `auto` (the only one lerobot saved), or a robot id "
        "(follower, so_follower/follower) looked up in that folder",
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
        help="before a session: run the checks, then start your command only if they pass; "
        "--sim-ref: against a render",
        description="relia guard [checks] -- <command ...>: runs each check asked for; any "
        "failure stops the command from starting (exit 1). Without a command it is a gate.",
    )
    gd.add_argument(
        "--calibration",
        help="lerobot calibration JSON, `auto` or a robot id (as check-calibration)",
    )
    gd.add_argument(
        "--calibration-ref",
        help="--calibration: the calibration recorded with the demos, compared joint by joint",
    )
    gd.add_argument("--tolerance", type=float, default=5.0, help="--calibration: degrees")
    gd.add_argument("--ref-image", help="reference frame (.png/.jpg via OpenCV or Pillow, or .npy)")
    gd.add_argument("--live-image", help="a live frame saved now, same size as the reference")
    gd.add_argument(
        "--sim-ref",
        action="store_true",
        help="the reference is a simulator's render: compare only where things are (shift, tilt, "
        "zoom), not brightness, colour or texture; a snapshot saved with it remembers it",
    )
    gd.add_argument(
        "--capture",
        action="append",
        help="or grab the live frame from this OpenCV camera index; with --save-ref/--ref, "
        "NAME=SOURCE per camera (repeat: --capture front=0 --capture wrist=1)",
    )
    gd.add_argument(
        "--min-fps",
        type=float,
        help="--capture: block when a live camera gives fewer frames per second than this "
        "(a frozen camera, one picture resent, always blocks)",
    )
    gd.add_argument("--policy", action="append", help="checkpoint, as check-robot (repeatable)")
    gd.add_argument("--camera", action="append", help="--policy: NAME=INDEX[:WxH]")
    gd.add_argument("--rename-map", help="--policy: robot -> policy feature names")
    gd.add_argument("--eval-cmd", help="a lerobot-eval command, quoted, checked as check-eval")
    gd.add_argument(
        "--server",
        metavar="URL",
        help="a remote policy server, checked as check-server: http(s):// JSON, ws(s):// OpenPI "
        "or zmq:// GR00T; blocks on a p95 over the deadline, NaN/Inf, changing shape or "
        "frozen actions",
    )
    gd.add_argument(
        "--fps", type=float,
        help="--server: control rate (without --chunk-size, the reply's chunk horizon is used)",
    )  # fmt: skip
    gd.add_argument("--chunk-size", type=int, help="--server: actions per chunk the robot plays")
    gd.add_argument("--deadline-ms", type=float, help="--server: round-trip budget in ms")
    gd.add_argument("--server-obs", metavar="FILE", help="--server: one real observation as JSON")
    gd.add_argument(
        "--server-stats",
        metavar="PATH",
        help="--server: the training data's action stats, as check-server --stats; blocks on a "
        "different action width or actions far outside the training range",
    )
    gd.add_argument("--server-n", type=int, default=10, help="--server: timed calls (default 10)")
    gd.add_argument(
        "--server-timeout", type=float, default=10.0, help="--server: seconds per call (default 10)"
    )
    gd.add_argument(
        "--server-wait",
        type=float,
        metavar="SECONDS",
        help="--server: keep trying this long while the server is still starting, as "
        "check-server --wait (default 0)",
    )
    gd.add_argument(
        "--save-ref",
        metavar="DIR",
        help="after recording: keep --calibration and a frame (--live-image or --capture) in DIR "
        "as the baseline; starts nothing, and never replaces a snapshot without --force",
    )
    gd.add_argument(
        "--ref",
        metavar="DIR",
        help="compare with the snapshot in DIR: its calibration and frame stand in for "
        "--calibration-ref and --ref-image",
    )
    gd.add_argument(
        "--force",
        action="store_true",
        help="start the command even if a check fails (--save-ref: replace the snapshot)",
    )
    gd.add_argument("--json", action="store_true", help="verdict as JSON when nothing is started")
    gd.add_argument(
        "--markdown",
        action="store_true",
        help="a paste-ready Markdown card (PR, issue, Hub card) instead of text",
    )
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
    ce.add_argument(
        "--markdown",
        action="store_true",
        help="a paste-ready Markdown card (PR, issue) instead of text",
    )
    ce.set_defaults(fn=cmd_check_eval)

    im = sub.add_parser(
        "import",
        help="turn lerobot-eval, inspect-robots, vla-evaluation-harness or IsaacLab-Arena output, "
        "or a CSV, into rows for compare/gate",
    )
    im.add_argument(
        "path",
        help="a lerobot-eval output folder (or eval_info.json), an inspect-robots log, a "
        "vla-evaluation-harness recording or aggregate JSON, an IsaacLab-Arena output folder "
        "(or episode_results*.jsonl), or a .csv with a success column (optional: seed or "
        "episode, task, axis, severity, label, steps)",
    )
    im.add_argument("--name", required=True, help="run name for these rows")
    im.add_argument("--policy", help="the checkpoint evaluated (needed for lerobot-eval output)")
    im.add_argument("--env", help="lerobot env type, e.g. libero (needed for lerobot-eval output)")
    im.add_argument("--scorer", help="inspect-robots: which scorer decides success")
    im.add_argument(
        "--benchmark", help="vla-evaluation-harness: which benchmark of a multi-benchmark recording"
    )
    im.add_argument(
        "--threshold", type=float, default=1.0, help="inspect-robots: success at or above"
    )
    im.add_argument("--out", required=True, help="folder for episodes.jsonl")
    im.add_argument(
        "--seed", type=int, default=1000,
        help="the --seed lerobot-eval ran with (0.7.1 output records each episode's own)",
    )  # fmt: skip
    im.add_argument("--task", help="task name, for older output that records none")
    im.add_argument("--policy-type", help="e.g. smolvla: refuse a language policy given the gym id")
    im.add_argument("--append", action="store_true", help="add a chunk run with another --seed")
    im.set_defaults(fn=cmd_import)

    rl = sub.add_parser("relabel", help="recompute failure labels from stored rewards")
    rl.add_argument("runs", nargs="+", help="episodes.jsonl files")
    rl.add_argument("--dry-run", action="store_true", help="count changes, write nothing")
    rl.set_defaults(fn=cmd_relabel)

    sub.help = argparse.SUPPRESS  # listed by stage in the epilog instead of one flat list
    p.epilog = _grouped_help(sub)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out) if isinstance(getattr(args, "out", None), str) else None
    had_out = out is not None and out.exists()
    from relia.core.store import BadRows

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

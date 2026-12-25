"""Paste-ready Markdown cards for check-demos, check-eval, check-server, guard, compare, rank, gate,
drift and transfer (`--markdown`).

Each card is drawn from the same report the command prints with `--json`, so the two never
disagree; the caller scrubs the server token from the finished text."""

from __future__ import annotations

from urllib.parse import urlsplit


def cell(text) -> str:
    """One table cell: pipes escaped, line breaks flattened."""
    return " ".join(str(text).split("\n")).replace("|", "\\|")


def _table(rows: list[tuple[str, object]]) -> list[str]:
    return ["| | |", "|---|---|", *(f"| {cell(k)} | {cell(v)} |" for k, v in rows)]


def endpoint(url: str) -> str:
    """scheme://host[:port]/path: no user, password, query or fragment (they can hold secrets)."""
    p = urlsplit(url)
    host = p.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = f":{p.port}" if p.port else ""
    return f"{p.scheme}://{host}{port}{p.path}"


def _pct(k: int, n: int, ci) -> str:
    return f"{k}/{n} ({100 * ci[0]:.0f}-{100 * ci[1]:.0f}%, 95%)"


def _metadata(found) -> list[str]:
    if found is None:
        return ["", "Metadata: not checked (no meta/info.json and meta/stats.json to read)."]
    if not found:
        return ["", "Metadata: no traps found in the normalization stats."]
    return ["", "Metadata:", *(f"- {cell(f['text'])}" for f in found)]


def _videos(d: dict | None) -> list[str]:
    if d is None:
        return []
    head, *rest = d["text"]
    return ["", cell(head), *([""] if rest else []), *(f"- {cell(x)}" for x in rest)]


def _one_camera(d: dict) -> list[str]:
    rows = [("Demos", d["n"]), ("Camera", d["camera"].split(".")[-1]),
            ("Ends still moving", _pct(d["moving"], d["n"], d["moving_interval"]))]  # fmt: skip
    out = _table(rows)
    if d["joints"]:
        out += ["", "| Joint | Look-alike demos far apart (95%) | Flagged |", "|---|---|---|"]
        for j in d["joints"]:
            out.append(f"| {cell(j['name'])} | {_pct(j['far'], d['n'], j['interval'])} | "
                       f"{'yes' if j['flagged'] else 'no'} |")  # fmt: skip
    return [*out, "", cell(d["sentence"])]


def demos_card(d: dict, code: int) -> str:
    verdict = "PASS" if code == 0 else "FAIL"
    if "datasets" in d:  # --stats-only on several datasets
        out = [f"### relia check-demos: {verdict} (normalization stats only)", "",
               "| Dataset | Format | Status | Findings |", "|---|---|---|---|",
               *(f"| {cell(x['dataset'])} | {x['format']} | {x['verdict']} | "
                 f"{len(x['findings'])} |" for x in d["datasets"])]  # fmt: skip
        for x in d["datasets"]:
            if x["findings"]:
                out += ["", f"#### {cell(x['dataset'])}", "",
                        *(f"- {cell(f['text'])}" for f in x["findings"])]  # fmt: skip
        out += ["", "Not checked: the demos themselves (run without --stats-only)."]
        return "\n".join(out)
    if "format" in d:  # --stats-only
        out = [f"### relia check-demos: {verdict} (normalization stats only)", "",
               *_table([("Dataset", d["dataset"]), ("Format", d["format"]),
                        ("Findings", len(d["findings"]))])]  # fmt: skip
        out += ["", *(f"- {cell(f['text'])}" for f in d["findings"])] if d["findings"] else []
        out += ["", "Not checked: the demos themselves (run without --stats-only)."]
        return "\n".join(out)
    if "video_check" in d and "sentence" not in d and "cameras" not in d:  # --videos-only
        out = [f"### relia check-demos: {verdict} (video lengths only)", "",
               *_table([("Dataset", d["dataset"])]), *_videos(d["video_check"])]  # fmt: skip
        why = d.get("not_checked") or "run without --videos-only"
        return "\n".join([*out, "", f"Not checked: the demos themselves ({cell(why)})."])
    if "cameras" in d:  # --camera all
        out = [f"### relia check-demos: {verdict}", "", *_table([("Dataset", d["dataset"])])]
        for cam in d["cameras"]:
            out += ["", f"#### Camera {cell(cam['camera'].split('.')[-1])}", "",
                    *_one_camera(cam)]  # fmt: skip
        return "\n".join([*out, *_metadata(d["metadata_findings"]), *_videos(d.get("video_check"))])
    if "a" in d:  # --compare
        out = [f"### relia check-demos: {verdict}"]
        for side in (d["a"], d["b"]):
            out += ["", f"#### {cell(side['dataset'])}", "", *_one_camera(side),
                    *_metadata(side["metadata_findings"]),
                    *_videos(side.get("video_check"))]  # fmt: skip
        return "\n".join(out)
    body = _one_camera(d)  # its table, with the dataset as the first row
    body.insert(2, f"| Dataset | {cell(d['dataset'])} |")
    out = [f"### relia check-demos: {verdict}", "", *body]
    return "\n".join([*out, *_metadata(d["metadata_findings"]), *_videos(d.get("video_check"))])


def eval_card(d: dict, code: int, env: str | None = None) -> str:
    """check-eval: known setup traps in a lerobot-eval command (each with its lerobot issue
    link), then notes that don't change the run's number. FAIL only under --strict (exit 1)."""
    n = len(d["warnings"])
    title = "PASS" if not n else "FAIL" if code else f"{n} trap{'s' * (n != 1)} found"
    rows = [("Policy", d["policy"]), ("Env", env or "not given (--env.type)"),
            ("Traps", n), ("Notes", len(d["notes"]))]  # fmt: skip
    out = [f"### relia check-eval: {title}", "", *_table(rows), ""]
    if n:
        out += [f"{n} thing{'s' * (n != 1)} to fix before this run counts:", "",
                *(cell(w["line"]) for w in d["warnings"])]  # fmt: skip
    else:
        out.append("No known traps found in this command.")
    if d["notes"]:
        out += ["", "Worth knowing (does not change this run's number; --strict ignores it):", "",
                *(cell(x["line"]) for x in d["notes"])]  # fmt: skip
    return "\n".join(out)


def load_text(c: dict) -> list[str]:
    """check-server --concurrency, in the words both the plain report and the card use."""
    how = f"{c['stagger_ms']:g} ms apart" if c["stagger_ms"] else "at the same moment"
    lat, late = c["latency_ms"], c["deadline_misses"]
    out = [f"{c['clients']} clients at once, sending {how}: {c['calls']} calls, "
           f"{c['failed_calls']} failed ({c['connections']})"]  # fmt: skip
    if lat:
        out.append(
            f"p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms, p99 {lat['p99']:.1f} ms, "
            f"max {lat['max']:.1f} ms"
            + ("" if late is None else f"; {late} of {c['calls'] - c['failed_calls']} over the "
               "deadline")
        )  # fmt: skip
        slow = max((p for p in c["per_client"] if p["p95"] is not None), key=lambda p: p["p95"])
        out.append(f"slowest client: number {slow['client']}, p95 {slow['p95']:.1f} ms")
    if c["replies_checked"]:
        out.append("every reply compared with the one its observation gets alone")
    else:
        out.append(f"replies not matched to their observations: {c['replies_reason']}")
    return out


def server_card(r: dict, code: int) -> str:
    lat = r["latency_ms"]
    if r["deadline_ms"] is None:
        deadline = (
            "not checked: the chunk size could not be taken from the server's reply"
            if r.get("fps") is not None
            else "not given (--fps, with or without --chunk-size, or --deadline-ms)"
        )
    else:
        ok = lat["p95"] <= r["deadline_ms"]
        deadline = f"{r['deadline_ms']:.1f} ms: p95 {'within' if ok else 'over'} it"
        if r.get("chunk_size_from") == "server reply":
            deadline += (
                f" ({r['chunk_size']} actions per chunk at {r['fps']:g} fps, taken from the "
                "server's reply: assumes the robot plays the whole chunk)"
            )
    shape = r["action_shape"] if r["action_shape"] is not None else "changes between calls"
    rows = [
        ("Endpoint", f"{endpoint(r['url'])} ({r['transport']})"),
        ("Calls", f"{r['calls']} timed after {r['warmup']} warm-up"),
        ("Latency", f"p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms, p99 {lat['p99']:.1f} ms, "
                    f"max {lat['max']:.1f} ms (n={r['calls']})"),
        ("Deadline", deadline),
        ("Actions", f"shape {shape}, {r['distinct_outputs']} distinct outputs for {r['calls']} "
                    "different inputs"),
    ]  # fmt: skip
    ab = r.get("action_bounds")
    if ab:
        if ab["got_dim"] != ab["expected_dim"]:
            rng = f"{ab['got_dim']} values per action, the training data has {ab['expected_dim']}"
        else:
            n_out = len(ab["out_of_range"])
            rng = (f"{ab['expected_dim']} dimensions vs the training {ab['range_from']} plus "
                   f"{ab['margin']:g} of each span: " + (f"{n_out} outside" if n_out
                                                          else "all inside"))  # fmt: skip
        rows.append(("Action range", rng))
    jumps = r.get("chunk_jumps")
    if jumps and jumps["checked"]:
        w = jumps["worst"]
        rows.append(("Chunk boundaries",
                     f"largest jump {w['ratio']:.1f}x the usual step, on {w['name']} "
                     f"({w['jump_max']:.3g} against {w['usual_step']:.3g} inside a chunk; "
                     f"{jumps['boundaries']} boundaries; "
                     + ("no limit set" if jumps["limit"] is None
                        else f"limit {jumps['limit']:g}x") + ")"))  # fmt: skip
    if load := r.get("concurrency"):
        head = f"{load['clients']} clients at once"
        rows.append((head, "; ".join(load_text(load)).removeprefix(f"{head}, ")))
    out = [f"### relia check-server: {'PASS' if code == 0 else 'FAIL'}", "", *_table(rows)]
    if r["problems"]:
        out += ["", *(f"- {cell(p)}" for p in r["problems"])]
    missing = []
    if not r["sensitivity_checked"]:
        missing.append("input sensitivity")
    if r["synthetic_probe"]:
        missing.append("the real observation size (a small synthetic probe was sent)")
    if not ab:
        missing.append("action range (--stats)")
    if jumps and not jumps["checked"]:
        missing.append(f"jumps at chunk boundaries ({jumps['reason']})")
    elif jumps and (off := [d["name"] for d in jumps["per_dimension"] if d["on_off"]]):
        missing.append(f"jumps of on/off actions ({', '.join(off)})")
    if missing:
        out += ["", "Not checked: " + "; ".join(missing) + "."]
    return "\n".join(out)


def guard_card(d: dict, code: int) -> str:
    title = "PASS" if code == 0 else "BLOCKED"
    out = [f"### relia guard: {title}", ""]
    for c in d["checks"]:
        out.append(f"- [{'x' if c['ok'] else ' '}] **{cell(c['check'])}**"
                   + (f" ({cell(c['mode'])})" if c.get("mode") else "")
                   + ("" if c["ok"] else " (failed)"))  # fmt: skip
        if c["lines"]:  # a fenced block keeps the aligned columns some checks print
            body = [line.replace("```", "'''") for line in c["lines"]]
            out += ["  ```text", *(f"  {line}" for line in body), "  ```"]
    return "\n".join(out)


def _pts(lo: float, hi: float) -> str:
    return f"{100 * lo:+.0f} to {100 * hi:+.0f} points"


def _who(verdict: str, a: str, b: str) -> str:
    return {"B better": f"{b} better", "A better": f"{a} better"}.get(verdict, verdict)


def _cell_name(d: dict) -> str:
    return "baseline" if d["axis"] == "baseline" else f"{d['axis']} {d['severity']:g}"


def _fallback(d: dict) -> list[str]:
    fb = d.get("score_fallback") or {}
    return [
        f"{n} of {run}'s rows record no score: they count as 1 for a success and 0 for a failure."
        for run, n in ((d["run_a"], fb.get("a", 0)), (d["run_b"], fb.get("b", 0)))
        if n
    ]


def _tail(d: dict, lines: list) -> list[str]:
    out = [cell(x) for x in lines if x]
    if d.get("setup_differs"):
        out.append("Setup differs: " + cell("; ".join(d["setup_differs"])))
    out += [cell(n) for n in d.get("notices") or []]
    return [x for line in out for x in ("", line)]  # one paragraph each


def compare_card(d: dict, code: int) -> str:
    """relia compare's verdict: one cell, --by-task or --sequential, on success or mean score."""
    a, b = d["run_a"], d["run_b"]
    if d.get("mode") == "by_task" and d.get("metric") == "score":
        out = [f"### relia compare: {cell(b)} vs {cell(a)} by task, mean score at baseline", "",
               f"| Task | {cell(a)} | {cell(b)} | Episodes | Change (95% CI) | Verdict |",
               "|---|---|---|---|---|---|"]  # fmt: skip
        for t in d["tasks"]:
            lo, hi = t["diff_ci"]
            out.append(f"| {cell(t['task'])} | {t['mean_a']:.3f} | {t['mean_b']:.3f} | {t['n']} | "
                       f"{100 * t['diff']:+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f}) | "
                       f"{cell(_who(t['verdict'], a, b))} |")  # fmt: skip
        n = len(d["tasks"])
        out += ["", f"Intervals hold for all {n} task{'s' if n != 1 else ''} at once (Bonferroni)."]
        few = [f"{t['task']}: {t['note']}." for t in d["tasks"] if t["note"]]
        return "\n".join(out + _tail(d, [*few, *_fallback(d)]))
    if d.get("mode") == "by_task":
        out = [f"### relia compare: {cell(b)} vs {cell(a)} by task", "",
               f"| Task | {cell(a)} | {cell(b)} | Change (95% CI) | Verdict |",
               "|---|---|---|---|---|"]  # fmt: skip
        for t in d["tasks"]:
            out.append(f"| {cell(t['task'])} | {t['k_a']}/{t['n']} | {t['k_b']}/{t['n']} | "
                       f"{_pts(*t['diff_ci'])} | {cell(_who(t['verdict'], a, b))} |")  # fmt: skip
        n = len(d["tasks"])
        out += ["", f"Intervals hold for all {n} task{'s' if n != 1 else ''} at once (Bonferroni)."]
        return "\n".join(out + _tail(d, []))
    metric = d.get("metric", "success")
    on = "mean score" if metric == "score" else "success"
    if d.get("mode") == "sequential":
        rows = [("Cell", _cell_name(d)), ("Metric", on),
                ("Pairs", f"{d['pairs_used']} of {d['pairs_total']}"),
                ("Stopped at", d["stopped_at"] if d["stopped_at"] else "did not stop"),
                ("E-value", f"{d['e_value']:.3g}")]  # fmt: skip
        out = [f"### relia compare: {cell(_who(d['verdict'], a, b))} (sequential, anytime-valid)",
               "", *_table(rows), "", cell(d["sentence"])]  # fmt: skip
        return "\n".join(out + _tail(d, [d.get("repeat_note"), *_fallback(d)]))
    if metric == "score":
        rows = [(a, f"mean {d['mean_a']:.3f} (n={d['n_a']})"),
                (b, f"mean {d['mean_b']:.3f} (n={d['n_b']})")]  # fmt: skip
        change = f"{d['diff']:+.3f} ({d['diff_ci'][0]:+.3f} to {d['diff_ci'][1]:+.3f}, 95%)"
    else:
        rows = [(a, _pct(d["k_a"], d["n_a"], d["ci_a"])), (b, _pct(d["k_b"], d["n_b"], d["ci_b"]))]
        lo, hi = d["diff_ci"]
        change = f"{100 * d['diff']:+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f}, 95%)"
    rows = [("Cell", _cell_name(d)), ("Metric", on), *rows, (f"Change ({b} − {a})", change),
            ("Paired", "yes" if d["paired"] else "no")]  # fmt: skip
    if d.get("episodes_needed"):
        rows.append(("More episodes to settle", f"about {d['episodes_needed']} each"))
    out = [f"### relia compare: {cell(_who(d['verdict'], a, b))}", "", *_table(rows), "",
           cell(d["sentence"])]  # fmt: skip
    more = [d.get("pairing")]
    if s := d.get("sim_to_real"):
        more.append(
            f"Sim-to-real: of {s['placements']} placements, {s['sim']} succeeded in sim and "
            f"{s['arm']} on the arm; {s['both']} in both, {s['only_sim']} only in sim, "
            f"{s['only_arm']} only on the arm."
        )
    return "\n".join(out + _tail(d, [*more, *_fallback(d)]))


def rank_card(d: dict, code: int) -> str:
    """relia rank's leaderboard: rank ranges and which gaps are real."""
    score = d.get("metric") == "score"
    out = [f"### relia rank: {len(d['rows'])} policies on {'mean score' if score else 'success'}",
           "", f"| Rank | Policy | {'Mean score' if score else 'Success rate'} (95% CI) | n | "
           "Rank range | Gap to next |", "|---|---|---|---|---|---|"]  # fmt: skip
    for r in d["rows"]:
        lo, hi = r["rank_range"]
        gap = "" if r["separated"] is None else ("clear" if r["separated"] else "not clear")
        if r["gap_ci"]:
            gap += f" ({r['gap_ci'][0]:+.2f} to {r['gap_ci'][1]:+.2f})"
        where = lo if lo == hi else f"{lo}-{hi}"
        out.append(f"| {r['rank']} | {cell(r['policy'])} | {r['mean']:.2f} ({r['ci'][0]:.2f} to "
                   f"{r['ci'][1]:.2f}) | {r['n']} | {where} | {gap} |")  # fmt: skip
    lines = [f"Clearly ahead of the next one: {d['clearly_ahead']} of {d['total_pairs']} "
             "(each pair at 95% on its own)."]  # fmt: skip
    if d["paired"] and d.get("seeds_assumed"):
        lines.append("Resampled by episode order (paired): a run recorded no seeds, so this "
                     "assumes every run used the same lerobot-eval --seed.")  # fmt: skip
    elif d["paired"]:
        lines.append("Resampled by shared slots (paired).")
    else:
        lines.append("Trials resampled per policy within each task; assumes they are independent "
                     "(rig or day effects would widen these).")  # fmt: skip
    if score:
        lines.append("Mean score is partial credit, 0 to 1 (success as 1/0 where a row has none).")
    if not d["same_groups"]:
        lines.append("Policies ran different tasks: their means are not comparable.")
    if d.get("skipped"):
        lines.append(f"Skipped {d['skipped']} rows with no score.")
    lines += d.get("score_notes") or []
    return "\n".join(out + _tail({"notices": d.get("notices")}, lines))


def gate_card(d: dict, code: int) -> str:
    """relia gate's verdict: each shared cell, current vs candidate, with family-wise intervals."""
    score = d.get("metric") == "score"
    rows = [("Current", d["main"]), ("Candidate", d["candidate"]),
            ("Metric", "mean score" if score else "success"),
            ("Family-wise confidence", f"{1 - d['alpha']:.0%} (alpha {d['alpha']:g})")]  # fmt: skip
    out = [f"### relia gate: {'PASS' if d['verdict'] == 'pass' else 'REGRESSION'}", "",
           *_table(rows), "", "| Cell | Current | Candidate | Change (family-wise CI) | Verdict |",
           "|---|---|---|---|---|"]  # fmt: skip
    for c, line in zip(d["cells"], d["lines"], strict=True):
        if score:
            cur = f"mean {c['mean_main']:.3f} (n={c['n_main']})"
            new = f"mean {c['mean_candidate']:.3f} (n={c['n_candidate']})"
        else:
            cur = f"{c['k_main']}/{c['n_main']} ({100 * c['rate_main']:.0f}%)"
            new = f"{c['k_candidate']}/{c['n_candidate']} ({100 * c['rate_candidate']:.0f}%)"
        change = _pts(*c["diff_ci"]) if c["diff_ci"] else "—"
        verdict = "REGRESSION" if c["verdict"] == "regression" else c["verdict"]
        if c["episodes_needed"]:
            verdict += f": about {c['episodes_needed']} episodes each would settle it"
        elif c["verdict"] == "unsettled" and "; " in line:  # one starting state, no spread
            verdict += ": " + line.split("; ", 1)[1]
        out.append(f"| {cell(c['cell'])} | {cur} | {new} | {change} | {cell(verdict)} |")
    n = len(d["cells"])
    level = f"{1 - d['alpha']:.0%}"
    lines = [f"Intervals hold for all {n} cells at once (family-wise {level}); the build fails "
             "only on a cell whose whole interval is below zero." if n != 1 else
             f"The change's interval is at {level}; the build fails only when all of it is below "
             "zero."]  # fmt: skip
    if score:
        lines.append("Mean score is partial credit, 0 to 1 (success as 1/0 where a row has none).")
    if d.get("setup_unrecorded"):
        lines.append(f"Setup not recorded for {', '.join(d['setup_unrecorded'])}: can't check "
                     "both used one setup.")  # fmt: skip
    return "\n".join(out + _tail(d, lines))


def drift_card(d: dict, code: int) -> str:
    """relia drift's verdict: the deployed rate or mean score against its baseline."""
    score = d.get("metric") == "score"
    ci = d.get("ci")
    if score:
        base = f"mean score {d['baseline']:.3f}"
        now = (
            "Mean score",
            "no episodes"
            if d.get("mean_score") is None
            else f"{d['mean_score']:.3f}" + (f" ({ci[0]:.3f} to {ci[1]:.3f}, 95%)" if ci else ""),
        )
    else:
        base = f"{100 * d['baseline']:.3g}%"
        now = ("Success rate", _pct(d["successes"], d["n"], ci) if ci else "no episodes")
    at = f"episode {d['alarm_at']}" if d["alarm_at"] is not None else "no alarm"
    rows = [("Metric", "mean score" if score else "success"), ("Baseline", base),
            ("Episodes watched", d["n"]), now,
            ("Evidence (e-value)", f"{d['e_value']:.3g} (alarm at {d['threshold']:g})"),
            ("Alarm at", at)]  # fmt: skip
    out = [f"### relia drift: {'DRIFT' if d['verdict'] == 'alarm' else 'OK'}", "",
           *_table(rows), "", cell(d["sentence"])]  # fmt: skip
    return "\n".join(out + _tail(d, list(d.get("score_notes") or [])))


def transfer_card(d: dict, code: int) -> str:
    """relia transfer's Sim-to-Real Transfer Card: each checkpoint's gap, then each pair's order."""
    from relia.core.transfer import gap_text, headline, side_text

    score = d["metric"] == "score"
    out = [f"### relia transfer: {cell(headline(d))}", "",
           f"| Checkpoint | Sim {'mean score' if score else 'success'} (95% CI) | "
           f"Real {'mean score' if score else 'success'} (95% CI) | "
           "Real − sim, points (95% CI) | Verdict |", "|---|---|---|---|---|"]  # fmt: skip
    for c in d["checkpoints"]:
        out.append(f"| {cell(c['name'])} | {side_text(c['sim'])} | {side_text(c['real'])} | "
                   f"{gap_text(c)} | {c['gap_verdict']} |")  # fmt: skip
    if d["pairs"]:
        out += ["", "| Pair | Does sim's order hold? | Detail |", "|---|---|---|"]
        out += [f"| {cell(p['a'])} vs {cell(p['b'])} | {p['status']} | {cell(p['sentence'])} |"
                for p in d["pairs"]]  # fmt: skip
    lines = ["Sim and real episodes are counted separately, baseline only."
             + (" Each pair is judged at 95% on its own." if d["pairs"] else "")]  # fmt: skip
    return "\n".join(out + _tail(d, [*lines, *d["notes"]]))

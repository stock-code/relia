"""Paste-ready Markdown cards for check-demos, check-eval, check-server and guard (`--markdown`).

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
    if "cameras" in d:  # --camera all
        out = [f"### relia check-demos: {verdict}", "", *_table([("Dataset", d["dataset"])])]
        for cam in d["cameras"]:
            out += ["", f"#### Camera {cell(cam['camera'].split('.')[-1])}", "",
                    *_one_camera(cam)]  # fmt: skip
        return "\n".join([*out, *_metadata(d["metadata_findings"])])
    if "a" in d:  # --compare
        out = [f"### relia check-demos: {verdict}"]
        for side in (d["a"], d["b"]):
            out += ["", f"#### {cell(side['dataset'])}", "", *_one_camera(side),
                    *_metadata(side["metadata_findings"])]  # fmt: skip
        return "\n".join(out)
    body = _one_camera(d)  # its table, with the dataset as the first row
    body.insert(2, f"| Dataset | {cell(d['dataset'])} |")
    out = [f"### relia check-demos: {verdict}", "", *body]
    return "\n".join([*out, *_metadata(d["metadata_findings"])])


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


def server_card(r: dict, code: int) -> str:
    lat = r["latency_ms"]
    if r["deadline_ms"] is None:
        deadline = "not given (--fps and --chunk-size, or --deadline-ms)"
    else:
        ok = lat["p95"] <= r["deadline_ms"]
        deadline = f"{r['deadline_ms']:.1f} ms: p95 {'within' if ok else 'over'} it"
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
    if missing:
        out += ["", "Not checked: " + "; ".join(missing) + "."]
    return "\n".join(out)


def guard_card(d: dict, code: int) -> str:
    title = "PASS" if code == 0 else "BLOCKED"
    out = [f"### relia guard: {title}", ""]
    for c in d["checks"]:
        out.append(f"- [{'x' if c['ok'] else ' '}] **{cell(c['check'])}**"
                   + ("" if c["ok"] else " (failed)"))  # fmt: skip
        if c["lines"]:  # a fenced block keeps the aligned columns some checks print
            body = [line.replace("```", "'''") for line in c["lines"]]
            out += ["  ```text", *(f"  {line}" for line in body), "  ```"]
    return "\n".join(out)

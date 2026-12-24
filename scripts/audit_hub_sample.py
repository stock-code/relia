"""How often do public robot datasets carry a normalization trap? Runs `relia check-demos
--stats-only` (metadata only: no video, no episodes) on a sample of the Hugging Face Hub's public
datasets tagged LeRobot, and accounts for every one of them.

The sample: the most downloaded datasets (Hub's 30-day count), plus datasets drawn at random from
all the others. Only the random part stands for the Hub as a whole. Each dataset is read at the
commit the Hub listed, so --rerun gives the same answers later.

Usage: python scripts/audit_hub_sample.py --out docs/hub-dataset-audit.json [--details FILE]
       python scripts/audit_hub_sample.py --rerun docs/hub-dataset-audit.json --out again.json
--details writes every dataset's findings, for checking them by hand; it is not committed."""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from relia.checks.dataset_stats import audit_path
from relia.core.stats import wilson

QUERY = (
    "https://huggingface.co/api/datasets?filter=LeRobot&sort=createdAt&direction=-1&limit=1000"
    "&expand[]=sha&expand[]=downloads&expand[]=createdAt"
)
RETRY = re.compile(r"HTTP (429|5\d\d)|timed out|urlopen error|Connection|IncompleteRead")
ROW = ("id", "sha", "group", "created")
CAMERA_FIX = "2026-07-06"  # lerobot 0.6.0, the first release with #3697
WAITS = (5, 20, 60, 120)  # the Hub's rate limit is a 5-minute window

# why a dataset couldn't be checked, by what relia's error says; the first match wins
REASONS = [
    ("no meta/stats.json (LeRobot v2.1: per-episode stats)", r"LeRobot v?2\.1.* no meta/stats"),
    ("no meta/stats.json (another version)", r"no meta/stats\.json|meta/stats\.json: HTTP 404"),
    ("no meta/info.json", r"meta/info\.json: HTTP 404"),
    ("gated: needs an accepted agreement", r"HTTP 40[13]"),
    ("malformed metadata", r"not valid JSON|not a JSON object|has no features"),
]  # fmt: skip


def hub_list() -> list[dict]:
    """Every public dataset tagged LeRobot: id, commit and 30-day downloads."""
    url, out = QUERY, []
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            out += json.load(r)
            nxt = re.search(r'<([^>]+)>; rel="next"', r.headers.get("link") or "")
        url = nxt and nxt.group(1)
    return list({d["id"]: d for d in out}.values())


def draw(listed: list[dict], popular: int, at_random: int, seed: int) -> list[dict]:
    """The sample, each {"id", "sha", "group", "created"}. Sorted by id before the draw, so the
    same list and seed give the same sample."""
    ranked = sorted(listed, key=lambda d: (-(d.get("downloads") or 0), d["id"]))
    top, rest = ranked[:popular], sorted(ranked[popular:], key=lambda d: d["id"])
    drawn = random.Random(seed).sample(rest, min(at_random, len(rest)))
    return [
        {"id": d["id"], "sha": d["sha"], "group": g, "created": d["createdAt"][:10]}
        for g, ds in (("popular", top), ("random", drawn))
        for d in ds
    ]


def reason(message: str) -> str:
    return next((name for name, pat in REASONS if re.search(pat, message)), "network or other")


def check(entry: dict, waits=WAITS) -> dict:
    """One dataset's outcome: its format and findings, or why it could not be read."""
    link = f"https://huggingface.co/datasets/{entry['id']}/tree/{entry['sha']}"
    for wait in (*waits, None):
        try:
            fmt, findings = audit_path(link)
            return {**entry, "format": fmt, "findings": findings}
        except (ValueError, OSError, http.client.HTTPException) as exc:
            message = f"{type(exc).__name__}: {exc}"
        if wait is None or not RETRY.search(message):
            break
        time.sleep(wait)
    return {**entry, "unreadable": reason(message), "message": message}


def kind(finding: dict) -> str:
    """What a finding touches: they are not equally serious, so they are counted apart."""
    issue, feature = finding["issue"], finding["feature"]
    if issue == "bad_names":
        return "names only"
    if "camera" in issue or "is a camera" in finding["text"]:
        return "camera stats"
    if issue == "near_zero_std" and feature == "action":
        return "action joint that never moves"
    return "state or action normalization"


def share(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "percent": round(100 * k / n, 1) if n else None,
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)]}  # fmt: skip


def summarize(results: list[dict]) -> dict:
    """Counts for one group. Every dataset is in `readable` or in `unreadable`."""
    read = [r for r in results if "findings" in r]
    codes = Counter(c for r in read for c in {f["issue"] for f in r["findings"]})
    kinds = Counter(c for r in read for c in {kind(f) for f in r["findings"]})
    camera = {}
    for when, old in (("uploaded_before_fix", True), ("uploaded_after_fix", False)):
        part = [r for r in read if (r["created"] < CAMERA_FIX) == old]
        bad = [r for r in part if any(f["issue"] == "impossible_camera_std" for f in r["findings"])]
        camera[when] = share(len(bad), len(part))
    return {
        "sampled": len(results),
        "owners": len({r["id"].split("/")[0] for r in results}),
        "readable": len(read),
        "formats": dict(sorted(Counter(r["format"] for r in read).items())),
        "unreadable": dict(Counter(r["unreadable"] for r in results if "findings" not in r)
                           .most_common()),
        "any_finding": share(sum(bool(r["findings"]) for r in read), len(read)),
        "by_kind": {c: share(k, len(read)) for c, k in kinds.most_common()},
        "impossible_camera_std": camera,
        "by_issue": {c: share(k, len(read)) for c, k in codes.most_common()},
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="the summary JSON to write")
    ap.add_argument("--details", help="also write every dataset's findings here")
    ap.add_argument("--rerun", help="check the datasets and commits of an earlier summary")
    ap.add_argument("--popular", type=int, default=250)
    ap.add_argument("--random", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.rerun:
        old = json.loads(Path(args.rerun).read_text())
        how = old["sampling"]
        sample = [dict(zip(ROW, row, strict=True)) for row in old["datasets"]]
    else:
        listed = hub_list()
        sample = draw(listed, args.popular, args.random, args.seed)
        how = {"query": QUERY, "listed": len(listed), "popular": args.popular,
               "random": args.random, "seed": args.seed,
               "date_utc": f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d}"}  # fmt: skip
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(check, sample):
            results.append(r)
            if len(results) % 50 == 0:
                print(f"{len(results)}/{len(sample)}", file=sys.stderr)
    groups = {g: summarize([r for r in results if r["group"] == g]) for g in ("popular", "random")}
    out = {"sampling": how, "all": summarize(results), **groups,
           "datasets": [[r[k] for k in ROW] for r in sample]}  # fmt: skip
    text = json.dumps(out, indent=1)
    text = re.sub(r"\[\s+([^][{}]+?)\s+\]", lambda m: f"[{re.sub(r'\s+', ' ', m[1])}]", text)
    Path(args.out).write_text(text + "\n")
    if args.details:
        Path(args.details).write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "datasets"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

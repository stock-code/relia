"""How often do public LeRobot v2.1 and Isaac-GR00T datasets carry a normalization trap? Runs
`relia check-demos --stats-only` (metadata only: no video, no episodes) on two random samples of
the Hugging Face Hub and accounts for every dataset drawn.

- lerobot: drawn from every public dataset tagged LeRobot. Its version is read from
  meta/info.json, and the v2.1 ones are checked.
- groot: drawn from every public dataset with gr00t or groot in its name or tags. The ones laid
  out for GR00T (meta/modality.json) are checked.
Each dataset is read at the commit the Hub listed, so --rerun gives the same answers later.

Usage: python scripts/audit_hub_v21_groot.py --out docs/hub-v21-groot-audit.json [--details FILE]
       python scripts/audit_hub_v21_groot.py --rerun docs/hub-v21-groot-audit.json --out again.json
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

from relia.checks import dataset_stats
from relia.core.stats import wilson

API = "https://huggingface.co/api/datasets?limit=1000&expand[]=sha&"
FRAMES = {
    "lerobot": ("filter=LeRobot&sort=createdAt&direction=-1",),
    "groot": ("search=gr00t", "search=groot", "filter=gr00t", "filter=groot", "filter=isaac-gr00t",
              "filter=GR00T"),
}  # fmt: skip
ROW = ("id", "sha", "group")
RETRY = re.compile(r"HTTP (429|5\d\d)|timed out|urlopen error|Connection|IncompleteRead")
WAITS = (5, 20, 60, 120, 240)  # the Hub's rate limit is a 5-minute window

# why a dataset couldn't be checked, by what relia's error says; the first match wins
REASONS = [
    ("neither stats.json nor episodes_stats.jsonl", r"no meta/stats\.json"),
    ("no meta/info.json", r"meta/info\.json: HTTP 404"),
    ("gated: needs an accepted agreement", r"HTTP 40[13]"),
    ("broken episodes_stats.jsonl", r"episodes_stats\.jsonl"),
    ("malformed metadata", r"not valid JSON|not a JSON object|has no features|codec|BOM"),
]  # fmt: skip
KINDS = {
    ("near_zero_std", True): "action that never or barely moves",
    ("near_zero_std", False): "state that never or barely moves",
    ("flat_quantiles", True): "motion lost between equal percentiles",
    ("flat_quantiles", False): "motion lost between equal percentiles",
}


def listed(group: str) -> dict[str, str]:
    """{id: commit} of every public dataset in a sampling frame."""
    out = {}
    for query in FRAMES[group]:
        url = API + query
        while url:
            with urllib.request.urlopen(url, timeout=60) as r:
                out.update({d["id"]: d["sha"] for d in json.load(r)})
                nxt = re.search(r'<([^>]+)>; rel="next"', r.headers.get("link") or "")
            url = nxt and nxt.group(1)
    return out


def draw(frame: dict[str, str], n: int, seed: int, group: str) -> list[dict]:
    """n datasets at random. Sorted by id first, so the same frame and seed give the same draw."""
    ids = random.Random(seed).sample(sorted(frame), min(n, len(frame)))
    return [{"id": i, "sha": frame[i], "group": group} for i in ids]


def _read(entry: dict) -> dict:
    """What relia says of one dataset, or `skipped` when it is not one this audit is about."""
    repo, sha = entry["id"], entry["sha"]
    out = {}
    if entry["group"] == "lerobot":
        info = dataset_stats._fetch(repo, sha, "info.json")
        out["version"] = str(info.get("codebase_version", "none given")).lstrip("v")
        if not out["version"].startswith("2.1"):
            return {**out, "skipped": "another version"}
    elif dataset_stats._fetch(repo, sha, "modality.json", missing_ok=True) is None:
        return {"skipped": "no meta/modality.json"}
    try:
        fmt, found = dataset_stats.audit_path(f"https://huggingface.co/datasets/{repo}/tree/{sha}")
    except (ValueError, OSError, http.client.HTTPException) as exc:
        return {**out, "error": f"{type(exc).__name__}: {exc}"}
    return {**out, "format": fmt, "findings": found}


def check(entry: dict, waits=WAITS) -> dict:
    """_read, with a rate limit or a network failure tried again."""
    for wait in (*waits, None):
        try:
            got = _read(entry)
        except (ValueError, OSError, http.client.HTTPException) as exc:
            got = {"error": f"{type(exc).__name__}: {exc}"}
        if "error" not in got or wait is None or not RETRY.search(got["error"]):
            break
        time.sleep(wait)
    if "error" in got:
        got["unreadable"] = next((name for name, pat in REASONS if re.search(pat, got["error"])),
                                 "network or other")  # fmt: skip
    return {**entry, **got}


def kind(f: dict) -> str:
    if f["issue"] == "bad_names":
        return "names only"
    if "camera" in f["issue"] or "is a camera" in f["text"]:
        return "camera stats"
    # GR00T names a dimension by its slice, action.arm[2], whatever column it comes from
    action = f["feature"] == "action" or str(f["name"]).startswith("action.")
    return KINDS.get((f["issue"], action), f["issue"])


def share(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "percent": round(100 * k / n, 1) if n else None,
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)]}  # fmt: skip


def summarize(results: list[dict]) -> dict:
    """Counts for one sample. Every dataset is in exactly one of `skipped`, `unreadable` (at the
    version or layout, or at the stats) and `readable`."""
    wanted = [r for r in results if "skipped" not in r]
    # an unreadable info.json leaves the version unknown: not counted as v2.1
    known = [r for r in wanted if r["group"] != "lerobot" or "version" in r]
    read = [r for r in known if "findings" in r]
    kinds = Counter(c for r in read for c in {kind(f) for f in r["findings"]})

    def owner(r: dict) -> str:
        return r["id"].split("/")[0]

    out = {
        "sampled": len(results),
        "skipped": dict(Counter(r["skipped"] for r in results if "skipped" in r)),
        "undetermined": dict(Counter(r["unreadable"] for r in wanted if r not in known)),
        "in_scope": share(len(known), len(results)),
        "unreadable": dict(Counter(r["unreadable"] for r in known if "findings" not in r)),
        "readable": share(len(read), len(known)),
        "stats_from_episodes": sum(r["format"].endswith("-v2.1") for r in read),
        "owners": len({owner(r) for r in read}),
        "any_finding": share(sum(bool(r["findings"]) for r in read), len(read)),
        "owners_with_a_finding": share(len({owner(r) for r in read if r["findings"]}),
                                       len({owner(r) for r in read})),
        "by_kind": {c: share(k, len(read)) for c, k in kinds.most_common()},
    }  # fmt: skip
    versions = Counter(r["version"] for r in results if "version" in r)
    return {**out, "versions": dict(versions.most_common())} if versions else out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="the summary JSON to write")
    ap.add_argument("--details", help="also write every dataset's findings here")
    ap.add_argument("--rerun", help="check the datasets and commits of an earlier summary")
    ap.add_argument("--lerobot", type=int, default=1500, help="datasets drawn (default 1500)")
    ap.add_argument("--groot", type=int, default=400, help="datasets drawn (default 400)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.rerun:
        old = json.loads(Path(args.rerun).read_text())
        how = old["sampling"]
        sample = [dict(zip(ROW, row, strict=True)) for row in old["datasets"]]
    else:
        frames = {g: listed(g) for g in FRAMES}
        sample = [e for g in FRAMES for e in draw(frames[g], getattr(args, g), args.seed, g)]
        how = {"queries": FRAMES, "listed": {g: len(f) for g, f in frames.items()},
               "seed": args.seed,
               "date_utc": f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d}"}  # fmt: skip
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(check, sample):
            results.append(r)
            if len(results) % 100 == 0:
                print(f"{len(results)}/{len(sample)}", file=sys.stderr)
    out = {"sampling": how,
           **{g: summarize([r for r in results if r["group"] == g]) for g in FRAMES},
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

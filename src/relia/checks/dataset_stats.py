"""check-demos --stats-only: a LeRobot dataset's meta/info.json and meta/stats.json, read
without lerobot or torch (a local folder, or a Hub dataset id over plain HTTPS).

Three traps that live only in the metadata and break training or rollout without an error:
- a joint whose std is near zero (lerobot #5289): an idle joint's std of 1.48e-6 turned a tiny
  move into a normalized value near 135,000 at rollout;
- a numeric feature declared in info.json with no entry in stats.json (#5719: add_features and
  modify_features write the column but not its stats, so the normalizer passes it through raw);
- stats that can't be right: NaN or Inf, a negative std, min above max.
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

from relia.checks.demos import action_names
from relia.checks.preflight import HUB_ID

NEAR_ZERO_STD = 1e-4
# bookkeeping columns: a single task or a fixed index is not a joint that stopped moving
INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
NUMERIC = ("float", "int", "uint")  # a bool column (e.g. next.done) is not normalized


def load(root: str) -> tuple[dict, dict]:
    """(info, stats) from a local dataset folder or a Hub dataset id. Raises ValueError for a
    path that is neither, a missing file or bad JSON; OSError for a network failure."""
    p = Path(root)
    if p.exists():
        meta = p / "meta"
        out = []
        for name in ("info.json", "stats.json"):
            f = meta / name
            if not f.exists():
                raise ValueError(f"{root}: no meta/{name} (is this a LeRobot dataset folder?)")
            out.append(_json(f.read_text(), f"{root}/meta/{name}"))
        return out[0], out[1]
    repo = root.removesuffix("/")
    if not HUB_ID.fullmatch(repo) or ".." in repo:
        raise ValueError(f"{root}: neither a folder nor a Hub dataset id (owner/name)")
    out = []
    for name in ("info.json", "stats.json"):
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/meta/{name}"
        with urllib.request.urlopen(url, timeout=30) as r:
            out.append(_json(r.read().decode(), f"{repo} meta/{name}"))
    return out[0], out[1]


def _json(text: str, where: str) -> dict:
    try:
        got = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{where} is not valid JSON: {exc}") from None
    if not isinstance(got, dict):
        raise ValueError(f"{where} is not a JSON object")
    return got


def _flat(v) -> list:
    if isinstance(v, list | tuple):
        return [x for item in v for x in _flat(item)]
    return [v]


def _numbers(v) -> list[float]:
    out = []
    for x in _flat(v):
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(math.nan)
    return out


def _is_numeric(spec: dict) -> bool:
    return str(spec.get("dtype", "")).startswith(NUMERIC)


def audit(info: dict, stats: dict) -> list[dict]:
    """Findings, each {"issue", "feature", "name", "value", "text"}; empty when clean."""
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("meta/info.json has no features")
    found = []
    for key, spec in features.items():
        if not isinstance(spec, dict) or not _is_numeric(spec) or key in INDEX_COLUMNS:
            continue
        if key not in stats:
            found.append({
                "issue": "missing_stats", "feature": key, "name": None, "value": None,
                "text": f"{key} is in meta/info.json but has no stats in meta/stats.json, so "
                "the normalizer passes it through raw (lerobot #5719: add_features and "
                "modify_features skip the stats). Recompute the dataset's stats.",
            })  # fmt: skip
            continue
        std = _numbers((stats[key] or {}).get("std", []))
        names = action_names(spec.get("names"), len(std))
        for name, s in zip(names, std, strict=True):
            if math.isfinite(s) and 0 <= s < NEAR_ZERO_STD:
                found.append({
                    "issue": "near_zero_std", "feature": key, "name": name, "value": s,
                    "text": f"{key} {name} has std {s:.3g}: it barely moves in the demos, so "
                    "normalizing divides by almost nothing and any small move becomes huge "
                    "at rollout, with no error (lerobot #5289). Drop the joint from the "
                    "features or keep it out of normalization.",
                })  # fmt: skip
    for key, st in stats.items():
        if not isinstance(st, dict) or key in INDEX_COLUMNS:
            continue
        found.extend(_broken(key, st))
    return found


def _broken(key: str, st: dict) -> list[dict]:
    out = []

    def add(name: str, value, why: str) -> None:
        out.append({"issue": "bad_stats", "feature": key, "name": name, "value": value,
                    "text": f"{key} {name}: {why}. Recompute the dataset's stats."})  # fmt: skip

    for field in ("mean", "std", "min", "max"):
        if field not in st:
            continue
        vals = _numbers(st[field])
        bad = [v for v in vals if not math.isfinite(v)]
        if bad:
            add(field, str(bad[0]), f"{len(bad)} value{'s' * (len(bad) != 1)} not a finite number")
        if field == "std" and any(v < 0 for v in vals if math.isfinite(v)):
            add(field, min(vals), "a negative standard deviation")
    if "min" in st and "max" in st:
        lo, hi = _numbers(st["min"]), _numbers(st["max"])
        if len(lo) == len(hi):
            above = [i for i, (a, b) in enumerate(zip(lo, hi, strict=True)) if a > b]
            if above:
                add("min", lo[above[0]], f"min is above max in {len(above)} place(s)")
    return out


def sentence(findings: list[dict]) -> str:
    if not findings:
        return (
            "Metadata: no trap found (checked: near-zero std #5289, features without stats "
            "#5719, NaN/Inf/negative std/min above max). The demos themselves were not loaded."
        )
    n = len(findings)
    return f"Metadata: {n} problem{'s' * (n != 1)} to fix before training:"

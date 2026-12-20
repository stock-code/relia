"""check-demos --stats-only: a LeRobot dataset's meta/info.json and meta/stats.json, read
without lerobot or torch (a local folder, or a Hub dataset id over plain HTTPS).

Three traps that live only in the metadata and break training or rollout without an error:
- a joint whose std is near zero (lerobot #5289): an idle joint's std of 1.48e-6 turned a tiny
  move into a normalized value near 135,000 at rollout;
- a numeric feature declared in info.json with no entry in stats.json (#5719: add_features and
  modify_features write the column but not its stats, so the normalizer passes it through raw);
- stats that can't be right: NaN or Inf, a negative std, min above max, quantiles out of order;
- a joint whose 1st and 99th percentiles are equal: pi05's QUANTILES normalization divides by
  q99 - q01 (lerobot #5716);
- feature names that are a string or don't match the feature's width (#5551), stats whose length
  doesn't match the feature's shape, fewer frames than episodes (#5333);
- a camera with no stats, or a std of zero (every frame the same: a blank or dead camera).
"""

from __future__ import annotations

import itertools
import json
import math
import re
import urllib.request
from pathlib import Path

from relia.checks.demos import action_names
from relia.checks.preflight import HUB_ID

NEAR_ZERO_STD = 1e-4
# bookkeeping columns: a single task or a fixed index is not a joint that stopped moving
INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
NUMERIC = ("float", "int", "uint")  # a bool column (e.g. next.done) is not normalized
CAMERA = ("video", "image")
BLANK_CAMERA_STD = 1e-3  # pixel std in 0..1; real cameras in 12 public sets: 0.009 to 0.31
QUANTILE = re.compile(r"q\d\d")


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
    found = _episodes(info)
    for key, spec in features.items():
        if isinstance(spec, dict) and str(spec.get("dtype")) in CAMERA:
            found.extend(_camera(key, stats.get(key)))
            continue
        if not isinstance(spec, dict) or not _is_numeric(spec) or key in INDEX_COLUMNS:
            continue
        found.extend(_names(key, spec))
        if key not in stats:
            found.append({
                "issue": "missing_stats", "feature": key, "name": None, "value": None,
                "text": f"{key} is in meta/info.json but has no stats in meta/stats.json, so "
                "the normalizer passes it through raw (lerobot #5719: add_features and "
                "modify_features skip the stats). Recompute the dataset's stats.",
            })  # fmt: skip
            continue
        st = stats[key] if isinstance(stats[key], dict) else {}
        found.extend(_shape(key, spec, st))
        std = _numbers(st.get("std", []))
        names = action_names(spec.get("names"), len(std))
        still = set()
        for name, s in zip(names, std, strict=True):
            if math.isfinite(s) and 0 <= s < NEAR_ZERO_STD:
                still.add(name)
                found.append({
                    "issue": "near_zero_std", "feature": key, "name": name, "value": s,
                    "text": f"{key} {name} has std {s:.3g}: it barely moves in the demos, so "
                    "normalizing divides by almost nothing and any small move becomes huge "
                    "at rollout, with no error (lerobot #5289). Drop the joint from the "
                    "features or keep it out of normalization.",
                })  # fmt: skip
        found.extend(_quantiles(key, st, action_names(spec.get("names"), len(std)), still))
    for key, st in stats.items():
        if not isinstance(st, dict) or key in INDEX_COLUMNS:
            continue
        found.extend(_broken(key, st))
    return found


def _width(spec: dict) -> int | None:
    shape = spec.get("shape")
    if not isinstance(shape, list | tuple) or not all(isinstance(d, int) for d in shape):
        return None
    return math.prod(shape)


def _episodes(info: dict) -> list[dict]:
    frames, eps = info.get("total_frames"), info.get("total_episodes")
    if not (isinstance(frames, int) and isinstance(eps, int)) or eps <= 0 or frames > eps:
        return []
    return [{
        "issue": "one_frame_episodes", "feature": None, "name": None, "value": frames,
        "text": f"meta/info.json counts {frames} frames over {eps} episodes: at most one frame "
        "an episode, which breaks training on frame deltas and chunks (lerobot #5333). Check "
        "the recording or conversion that wrote it.",
    }]  # fmt: skip


def _names(key: str, spec: dict) -> list[dict]:
    names, width = spec.get("names"), _width(spec)
    if names is None:
        return []
    if isinstance(names, dict):
        flat = [n for v in names.values() if isinstance(v, list | tuple) for n in v]
        ok = len(flat) == width if width is not None and flat else bool(flat)
    elif isinstance(names, list | tuple):
        ok = width is None or len(names) == width
    else:
        ok = False
    if ok:
        return []
    got = (
        f"a {type(names).__name__}"
        if not isinstance(names, list | tuple | dict)
        else (f"{len(names) if isinstance(names, list | tuple) else 'a dict of'} names")
    )
    return [{
        "issue": "bad_names", "feature": key, "name": None, "value": str(names)[:80],
        "text": f"{key} names are {got} for a feature of width {width}: tools that pair "
        "names with values (lerobot #5551) read the wrong joint or fail. Write one name per "
        "value.",
    }]  # fmt: skip


def _shape(key: str, spec: dict, st: dict) -> list[dict]:
    width = _width(spec)
    if width is None:
        return []
    for field in ("std", "mean", "min", "max"):
        if field in st and len(_flat(st[field])) != width:
            n = len(_flat(st[field]))
            return [{
                "issue": "stats_shape_mismatch", "feature": key, "name": field, "value": n,
                "text": f"{key} {field} has {n} values for a feature of width {width}: the "
                "stats belong to another version of this feature. Recompute the dataset's "
                "stats.",
            }]  # fmt: skip
    return []


def _quantiles(key: str, st: dict, names: list[str], skip: set[str]) -> list[dict]:
    qs = sorted((int(k[1:]), k) for k in st if QUANTILE.fullmatch(k))
    if not qs:
        return []
    cols = [_numbers(st[k]) for _, k in qs]
    width = min(len(c) for c in cols)
    names = action_names(names, width) if len(names) != width else names
    out = []
    for j in range(width):
        vals = [c[j] for c in cols]
        if not all(math.isfinite(v) for v in vals):
            continue  # reported as bad_stats
        if any(b < a for a, b in itertools.pairwise(vals)):
            out.append({
                "issue": "bad_quantiles", "feature": key, "name": names[j], "value": vals,
                "text": f"{key} {names[j]}: quantiles {', '.join(k for _, k in qs)} are not in "
                "order. Recompute the dataset's stats.",
            })  # fmt: skip
            continue
        q = dict(zip((k for _, k in qs), vals, strict=True))
        if "q01" in q and "q99" in q and abs(q["q99"] - q["q01"]) < NEAR_ZERO_STD:
            if names[j] in skip:
                continue  # already reported as a near-zero std
            out.append({
                "issue": "flat_quantiles", "feature": key, "name": names[j], "value": q["q01"],
                "text": f"{key} {names[j]} has q01 = q99 = {q['q01']:.4g}: pi05's QUANTILES "
                "normalization divides by q99 - q01, so any move off that value becomes huge "
                "(lerobot #5716). Use MEAN_STD for this feature or drop the joint.",
            })  # fmt: skip
    return out


def _camera(key: str, st) -> list[dict]:
    if not isinstance(st, dict):
        return [{
            "issue": "missing_stats", "feature": key, "name": None, "value": None,
            "text": f"{key} is a camera in meta/info.json with no stats in meta/stats.json: a "
            "policy that normalizes images by the dataset's mean and std has none to use. "
            "Recompute the dataset's stats.",
        }]  # fmt: skip
    std = [v for v in _numbers(st.get("std", [])) if math.isfinite(v)]
    if std and max(abs(v) for v in std) < BLANK_CAMERA_STD:
        return [{
            "issue": "blank_camera_stats", "feature": key, "name": None, "value": max(std),
            "text": f"{key} has a pixel std of {max(std):.2g} in every channel: every frame "
            "looks the same, as a blank, covered or disconnected camera would. Look at a few "
            "frames before training.",
        }]  # fmt: skip
    return []


def _broken(key: str, st: dict) -> list[dict]:
    out = []

    def add(name: str, value, why: str) -> None:
        out.append({"issue": "bad_stats", "feature": key, "name": name, "value": value,
                    "text": f"{key} {name}: {why}. Recompute the dataset's stats."})  # fmt: skip

    for field in ("mean", "std", "min", "max", *sorted(k for k in st if QUANTILE.fullmatch(k))):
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


def sentence(findings: list[dict], stats_only: bool = False) -> str:
    if not findings:
        return (
            "Metadata: no trap found (checked: near-zero std #5289, features without stats "
            "#5719, NaN/Inf/negative std/min above max, quantiles #5716, names #5551, stats "
            "shapes, one-frame episodes #5333, camera stats)."
            + (" The demos themselves were not loaded." if stats_only else "")
        )
    n = len(findings)
    return f"Metadata: {n} problem{'s' * (n != 1)} to fix before training:"

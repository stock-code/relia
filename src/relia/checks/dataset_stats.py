"""check-demos --stats-only: a dataset's normalization stats, read without lerobot or torch.
Three formats: a LeRobot dataset's meta/info.json + meta/stats.json (a local folder, or a Hub
dataset id over plain HTTPS; LeRobot v2.1 has meta/episodes_stats.jsonl instead, which is
combined); an OpenPI norm_stats.json; an Isaac-GR00T meta/stats.json + meta/modality.json (the
slice map that names each part of the state and action vectors).

Three traps that live only in the metadata and break training or rollout without an error:
- a joint whose std is near zero (lerobot #5289): an idle joint's std of 1.48e-6 turned a tiny
  move into a normalized value near 135,000 at rollout;
- a numeric feature declared in info.json with no entry in stats.json (#5719: add_features and
  modify_features write the column but not its stats, so the normalizer passes it through raw);
- stats that can't be right: NaN or Inf, a negative std, min above max, quantiles out of order;
- an integer or bool policy feature (#5852): the normalizer casts the stats to its dtype, so a
  std of 0.4 becomes 0 and values reach 1e8, and a bool feature crashes;
- a joint whose 1st and 99th percentiles are equal: pi05's QUANTILES normalization divides by
  q99 - q01;
- feature names that are a string or don't match the feature's width (#5551), stats whose length
  doesn't match the feature's shape, fewer frames than episodes (#5333);
- a camera with no stats, one that recorded only black, a std of zero (every frame the same: a
  blank or dead camera), or a std its own quantiles rule out: lerobot 0.4.0 to 0.5.1 overflowed
  uint8 pixels (fixed by #3697 in 0.6.0, which leaves the stats already written as they are).

Only what lerobot normalizes is held to its normalizer: cameras, observation.* and "action".
"""

from __future__ import annotations

import http.client
import itertools
import json
import math
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from relia.checks.demos import action_names
from relia.checks.preflight import hub_repo

NEAR_ZERO_STD = 1e-4
# bookkeeping columns: a single task or a fixed index is not a joint that stopped moving
INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
NUMERIC = ("float", "int", "uint")  # a bool column gets the dtype check only (_dtype)
CAMERA = ("video", "image")
WHOLE = ("int", "uint")
# typed ENV by lerobot, which its policies' normalizers skip (gaussian_actor's aside)
ENV_STATE = "observation.environment_state"
PADDING = re.compile(r"(pad|padding|zero)[_\d]*", re.IGNORECASE)
# A tenth of the pixels lie below q10 and a tenth above q90, so std >= sqrt(0.05) (q90 - q10), 0.22
# of the spread. That holds within an episode. Over many, lerobot 0.7.0 stores the lowest q10 and
# the highest q90 of any episode (#3804), hence the lower limit: a right std falls below 0.05 only
# for a nearly uniform image (std under 0.05) with an odd episode or two.
IMPOSSIBLE_CAMERA_STD = 0.05
# both checked on lerobot 0.7.0, whose recompute_stats leaves cameras as they were
CAMERA_NOTE = (
    "By default lerobot-train uses ImageNet's camera stats instead, so this bites with "
    "--dataset.use_imagenet_stats=false or in code that reads stats.json. To recompute: python -m "
    "lerobot.scripts.augment_dataset_quantile_stats --repo-id=<owner/name> --overwrite, which "
    "also pushes to the Hub (lerobot-edit-dataset's recompute_stats skips cameras)."
)
# The brightest pixel of a camera that saw only black. In 3,662 cameras of 1,080 public datasets
# (Dec 2026) it is under 0.1 for three, all black, and 0.62 or more for every other. The mean and
# q99 won't do: a touch sensor is dark until something presses it.
BLACK_CAMERA_MAX = 0.1
BLANK_CAMERA_STD = 1e-3  # pixel std in 0..1; real cameras in 12 public sets: 0.009 to 0.31
QUANTILE = re.compile(r"q\d\d")
EPISODES = "episodes_stats.jsonl"  # LeRobot v2.1's per-episode stats, under meta/


def _folder_stats(d: Path, where: str) -> tuple[dict | None, int]:
    """(stats, how many episodes of episodes_stats.jsonl they were combined from: 0 for a
    stats.json) of a meta folder; (None, 0) when it holds neither file."""
    if (d / "stats.json").is_file():
        return _json((d / "stats.json").read_text(), f"{where}: stats.json"), 0
    if not (d / EPISODES).is_file():
        return None, 0
    lines = (d / EPISODES).read_text().split("\n")
    return combine_episodes(lines, f"{where}: {EPISODES}"), _count(lines)


def _count(lines: list[str]) -> int:
    return sum(bool(x.strip()) for x in lines)


def _hub_stats(repo: str, rev: str) -> tuple[dict | None, int]:
    """_folder_stats, for a Hub dataset."""
    stats = _fetch(repo, rev, "stats.json", missing_ok=True)
    if stats is not None:
        return stats, 0
    text = _download(repo, rev, EPISODES, missing_ok=True)
    if text is None:
        return None, 0
    lines = text.split("\n")
    return combine_episodes(lines, f"{repo} meta/{EPISODES}"), _count(lines)


def combine_episodes(lines: Iterable[str], where: str) -> dict:
    """A v2.1 dataset's stats, from one JSON line per episode: {"episode_index", "stats":
    {feature: {mean, std, min, max, count}}}. Combined as lerobot's v2.1 -> v3.0 converter does
    (aggregate_stats): mean and std over all frames, the lowest min, the highest max, and for a
    quantile the outermost one. One episode is held at a time. ValueError names a broken line."""
    import numpy as np

    out: dict[str, dict] = {}
    n = 0
    for n, line in enumerate(filter(str.strip, lines), 1):
        at = f"{where} line {n}"
        row = _json(line, at)
        if not isinstance(row.get("stats"), dict):
            raise ValueError(f"{at}: no stats object")
        for key, raw in row["stats"].items():
            if key in INDEX_COLUMNS:  # never checked, and some writers leave out their std
                continue
            if not isinstance(raw, dict):
                raise ValueError(f"{at}: {key}'s stats are not an object")
            try:
                st = {f: np.atleast_1d(np.asarray(v, dtype=np.float64)) for f, v in raw.items()}
            except (TypeError, ValueError):
                raise ValueError(f"{at}: {key}'s stats hold something that is no number") from None
            if gone := [f for f in ("mean", "std", "count") if f not in st]:
                raise ValueError(f"{at}: {key} has no {gone[0]}")
            if (st["std"] < 0).any():  # squared below, so no later check would see the sign
                raise ValueError(f"{at}: {key} has a negative standard deviation")
            st["var"] = st.pop("std") ** 2
            old = out.get(key)
            if old is None:
                out[key] = st
                continue
            for f in st:
                if f in old and old[f].shape != st[f].shape:
                    raise ValueError(
                        f"{at}: {key} {f} has shape {st[f].shape}, the episodes before "
                        f"{old[f].shape}, so they can't be combined"
                    )
            total = old["count"] + st["count"]
            # counts are [frames]: shaped to divide a mean of any number of axes
            k, m = (c.reshape(-1, *[1] * (st["mean"].ndim - 1)) for c in (st["count"], total))
            step = st["mean"] - old["mean"]
            with np.errstate(invalid="ignore", divide="ignore"):  # NaN stats stay NaN
                share = k / m
                old["var"] += (st["var"] - old["var"]) * share + step**2 * share * (1 - share)
                old["mean"] += step * share
            old["count"] = total
            for f in set(old) - {"mean", "var", "count"}:
                if f not in st:  # lerobot drops a quantile that some episode lacks
                    del old[f]
                elif f == "min" or (QUANTILE.fullmatch(f) and int(f[1:]) <= 50):
                    old[f] = np.minimum(old[f], st[f])
                else:
                    old[f] = np.maximum(old[f], st[f])
    if not n:
        raise ValueError(f"{where} holds no episodes")
    return {
        key: {("std" if f == "var" else f): (np.sqrt(v) if f == "var" else v).tolist()
              for f, v in st.items()}
        for key, st in out.items()
    }  # fmt: skip


def load(root: str) -> tuple[dict, dict]:
    """(info, stats) from a local dataset folder or a Hub dataset id, as _load."""
    return _load(root)[:2]


def _load(root: str) -> tuple[dict, dict, int]:
    """(info, stats, how many episodes' stats were combined into them, if any). Raises ValueError
    for a path that is neither, a missing file or bad JSON; OSError for a network failure."""
    p = Path(root)
    if p.exists():
        meta = p / "meta"
        if not (meta / "info.json").exists():
            raise ValueError(f"{root}: no meta/info.json (is this a LeRobot dataset folder?)")
        info = _json((meta / "info.json").read_text(), f"{root}/meta/info.json")
        stats, combined = _folder_stats(meta, root)
        if stats is None:
            raise ValueError(_no_stats(root, info))
        return info, stats, combined
    repo, rev = _hub(root)
    info = _fetch(repo, rev, "info.json")
    stats, combined = _hub_stats(repo, rev)
    if stats is None:
        raise ValueError(_no_stats(repo, info))
    return info, stats, combined


def convert_command(repo_id: str | None, root: str | None) -> str:
    """lerobot's v2.1 -> v3.0 converter for this dataset. --push-to-hub=false always: the
    converter pushes to the Hub by default."""
    import shlex

    cmd = "python -m lerobot.scripts.convert_dataset_v21_to_v30 "
    cmd += f"--repo-id={repo_id or '<owner/name>'}"
    if root is not None:
        cmd += f" --root={shlex.quote(root)}"
    return cmd + " --push-to-hub=false"


def _no_stats(where: str, info: dict) -> str:
    """Why a dataset with meta/info.json has no stats to check, and what to do."""
    version = str(info.get("codebase_version", "an unknown version"))
    msg = f"{where}: a LeRobot {version} dataset with no meta/stats.json"
    if version.lstrip("v").startswith("2.1"):
        msg += f" and no meta/{EPISODES}, where v2.1 keeps each episode's stats"
    return msg + ", so there are no normalization stats to check"


def _hub(root: str) -> tuple[str, str]:
    """(owner/name, revision) of a Hub dataset id or a pasted huggingface.co dataset link."""
    hub = hub_repo(root, "dataset")
    if hub is None:
        raise ValueError(
            f"{root}: neither a folder nor a Hugging Face Hub dataset id (owner/name) or link"
        )
    return hub


def _fetch(repo: str, rev: str, name: str, missing_ok: bool = False) -> dict | None:
    """The JSON object in meta/<name> of a Hub dataset; None and errors as _download."""
    text = _download(repo, rev, name, missing_ok)
    return None if text is None else _json(text, f"{repo} meta/{name}")


def _download(repo: str, rev: str, name: str, missing_ok: bool = False) -> str | None:
    """The text of meta/<name> of a Hub dataset; None for a 404 when missing_ok (the file isn't
    there). Any other HTTP or network failure, a cut download included, raises OSError."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/meta/{name}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        if missing_ok and e.code == 404:
            return None
        raise OSError(f"{repo} meta/{name}: HTTP {e.code} {e.reason}") from None
    except http.client.IncompleteRead:
        raise OSError(f"{repo} meta/{name}: Connection closed before the whole file") from None


def _groot_stats(got: tuple[dict | None, int], where: str) -> tuple[dict, int]:
    if got[0] is None:
        raise ValueError(
            f"{where}: a GR00T dataset with no meta/stats.json yet (GR00T writes it the first "
            f"time it loads the dataset) and no meta/{EPISODES} to read instead"
        )
    return got  # type: ignore[return-value]


def _hub_groot(root: str) -> tuple[dict, dict, dict | None, int] | None:
    """(stats, modality, info or None, how many episodes' stats were combined, if any) when a Hub
    dataset is an Isaac-GR00T one (it has meta/modality.json); None for a plain LeRobot one."""
    repo, rev = _hub(root)
    modality = _fetch(repo, rev, "modality.json", missing_ok=True)
    if modality is None:
        return None
    stats, combined = _groot_stats(_hub_stats(repo, rev), repo)
    return stats, modality, _fetch(repo, rev, "info.json", True), combined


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


def _normalized(key: str) -> bool:
    """Whether lerobot's normalizer is ever handed this (non-camera) feature. It passes over
    next.reward, success, camera_extrinsics.*, action.* and the rest, whatever their stats."""
    return key == "action" or (key.startswith("observation.") and key != ENV_STATE)


def _padding(name: str, st: dict, i: int) -> bool:
    """A dimension named as padding whose every value is 0: it is 0 at rollout too."""
    if not PADDING.fullmatch(name):
        return False
    vals = [_numbers(st[f]) for f in ("mean", "std", "min", "max") if f in st]
    return all(i < len(v) and v[i] == 0 for v in vals)


def audit(info: dict, stats: dict) -> list[dict]:
    """Findings, each {"issue", "feature", "name", "value", "text"}; empty when clean."""
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("meta/info.json has no features")
    found = _episodes(info)
    for key, spec in features.items():
        if isinstance(spec, dict) and str(spec.get("dtype")) in CAMERA:
            found.extend(_camera(key, stats.get(key), _is_depth(spec)))
            continue
        if isinstance(spec, dict):
            found.extend(_dtype(key, str(spec.get("dtype")), stats.get(key)))
        if not isinstance(spec, dict) or not _is_numeric(spec) or key in INDEX_COLUMNS:
            continue
        if _normalized(key):  # lerobot never pairs the other columns' names with anything
            found.extend(_names(key, spec))
        if key not in stats:
            if not _normalized(key):
                continue
            found.append({
                "issue": "missing_stats", "feature": key, "name": None, "value": None,
                "text": f"{key} is in meta/info.json but has no stats in meta/stats.json, so "
                "the normalizer passes it through raw (lerobot #5719: add_features and "
                "modify_features skip the stats). Recompute the dataset's stats.",
            })  # fmt: skip
            continue
        st = stats[key] if isinstance(stats[key], dict) else {}
        found.extend(_shape(key, spec, st))
        if not _normalized(key):
            continue
        std = _numbers(st.get("std", []))
        names = action_names(spec.get("names"), len(std))
        still = set()
        for i, (name, s) in enumerate(zip(names, std, strict=True)):
            if math.isfinite(s) and 0 <= s < NEAR_ZERO_STD:
                still.add(name)
                if _padding(name, st, i):
                    continue
                why = (
                    "a policy trained on them can't move it, since lerobot multiplies the "
                    "policy's output by this std at rollout. Fine if it should stay still; if "
                    "not, record demos that move it."
                    if key == "action"
                    else "normalizing divides by almost nothing and any small move becomes huge "
                    "at rollout, with no error (lerobot #5289). Drop the joint from the "
                    "features or keep it out of normalization."
                )
                found.append({
                    "issue": "near_zero_std", "feature": key, "name": name, "value": s,
                    "text": f"{key} {name} has std {s:.3g}: it barely moves in the demos, so {why}",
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
        if len(names) == 1 and isinstance(names[0], list | tuple):
            names = names[0]  # one name per value, a level down (Unitree's converter)
        # a feature with rows and columns may name its axes instead, as lerobot's cameras do
        ok = width is None or len(names) == width or 1 < len(spec["shape"]) == len(names)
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


def _dtype(key: str, dtype: str, st) -> list[dict]:
    """An integer or bool feature that lerobot's NormalizerProcessorStep normalizes: it casts the
    stats to the feature's dtype. It is handed observation.* and the exact "action" key only, and
    passes a feature without stats through untouched."""
    if not _normalized(key):
        return []
    whole = dtype.startswith(WHOLE)
    if not isinstance(st, dict) or not st or not (whole or dtype == "bool"):
        return []
    text = f"{key} is {dtype}, and lerobot's normalizer casts the stats to that dtype "
    if whole:
        std = [v for v in _numbers(st.get("std", [])) if math.isfinite(v)]
        cut = [v for v in std if 0 < v < 1]
        mean = [v for v in _numbers(st.get("mean", [])) if math.isfinite(v)]
        why = []
        if cut:
            why.append(
                f"std {min(cut):.3g} becomes 0, so MEAN_STD divides by 1e-8 and values reach "
                "1e8 with no error"
            )
        elif any(v != int(v) for v in std + mean):
            why.append(
                "its mean and std are cut to whole numbers, so MEAN_STD gives wrong values with "
                "no error"
            )
        if key == "action":
            why.append(
                "the other features' stats are cut to whole numbers too, and a saved checkpoint "
                "(state_dict()) keeps them that way"
            )
        if not why:
            return []
        text += f"(lerobot #5852): {'; '.join(why)}."
    else:
        text += "and subtracts, which raises NotImplementedError on bool (lerobot #5852)."
    return [{
        "issue": "non_float_policy_feature", "feature": key, "name": None, "value": dtype,
        "text": f"{text} Cast it to float32 before normalization.",
    }]  # fmt: skip


def _shape(key: str, spec: dict, st: dict) -> list[dict]:
    width = _width(spec)
    if width is None:
        return []
    # lerobot keeps one stat per value of the last axis when a feature has rows and columns
    fits = {width, spec["shape"][-1]} if len(spec["shape"]) > 1 else {width}
    for field in ("std", "mean", "min", "max"):
        if field in st and len(_flat(st[field])) not in fits:
            n = len(_flat(st[field]))
            return [{
                "issue": "stats_shape_mismatch", "feature": key, "name": field, "value": n,
                "text": f"{key} {field} has {n} values for a feature of width {width}: the "
                "stats belong to another version of this feature. Recompute the dataset's "
                "stats.",
            }]  # fmt: skip
    return []


def _label(key: str, name: str) -> str:
    return name if name.startswith((f"{key}[", "state.", "action.")) else f"{key} {name}"


FLAT_WHY = {
    "lerobot": "pi05's QUANTILES normalization divides by q99 - q01, so any move off that value "
    "becomes huge. Use MEAN_STD for this feature or drop the joint.",
    "openpi": "openpi's quantile normalization (every model but pi0) divides by q99 - q01 + "
    "1e-6, so any move off that value becomes huge. Recompute the stats on data where it moves, "
    "or drop the dimension.",
}


def _quantiles(
    key: str, st: dict, names: list[str], skip: set[str], fmt: str = "lerobot"
) -> list[dict]:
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
                "text": f"{_label(key, names[j])}: quantiles "
                f"{', '.join(k for _, k in qs)} are not in "
                "order. Recompute the dataset's stats.",
            })  # fmt: skip
            continue
        q = dict(zip((k for _, k in qs), vals, strict=True))
        if "q01" in q and "q99" in q and abs(q["q99"] - q["q01"]) < NEAR_ZERO_STD:
            if names[j] in skip:
                continue  # already reported as a near-zero std
            out.append({
                "issue": "flat_quantiles", "feature": key, "name": names[j], "value": q["q01"],
                "text": f"{_label(key, names[j])} has q01 = q99 = {q['q01']:.4g}: "
                + FLAT_WHY[fmt],
            })  # fmt: skip
    return out


def _impossible_std(st: dict) -> float | None:
    """The largest std / (q90 - q10) over a camera's channels when no channel's std is possible;
    None when any could be right, or there are no quantiles to hold it to."""
    std, lo, hi = (_numbers(st.get(f, [])) for f in ("std", "q10", "q90"))
    if not std or not len(std) == len(lo) == len(hi):
        return None
    ratios = [s / (b - a) for s, a, b in zip(std, lo, hi, strict=True) if b - a > 0.02 and s >= 0]
    worst = max(ratios, default=1.0)
    return max(worst, 1e-9) if worst < IMPOSSIBLE_CAMERA_STD else None


def _is_depth(spec: dict) -> bool:
    """Whether lerobot marks it as a depth map, where dark means near, not covered: `is_depth_map`
    in the feature's info since 0.7, `video.is_depth_map` there or in video_info before."""
    infos = [i for i in (spec.get("info"), spec.get("video_info")) if isinstance(i, dict)]
    return any(i.get("is_depth_map") or i.get("video.is_depth_map") for i in infos)


def _camera(key: str, st, depth: bool = False) -> list[dict]:
    if not isinstance(st, dict):
        return [{
            "issue": "missing_stats", "feature": key, "name": None, "value": None,
            "text": f"{key} is a camera in meta/info.json with no stats in meta/stats.json: a "
            f"policy that normalizes images by the dataset's mean and std has none. {CAMERA_NOTE}",
        }]  # fmt: skip
    std = _numbers(st.get("std", []))
    if not all(map(math.isfinite, std)):
        return []  # reported as bad_stats
    ratio = _impossible_std(st)
    still = bool(std) and max(abs(v) for v in std) < BLANK_CAMERA_STD
    high = _numbers(st.get("max") or [])
    black = bool(high) and all(0 <= v < BLACK_CAMERA_MAX for v in high) and not depth
    if std and black and (ratio or not still):
        return [{
            "issue": "black_camera", "feature": key, "name": None, "value": max(high),
            "text": f"{key} looks black or covered for the whole recording: the brightest pixel "
            f"in its stats is {max(high):.2g} on a scale of 0 to 1 (std {max(std):.2g}). A policy "
            "can't learn from it. Watch some of the video before training.",
        }]  # fmt: skip
    if ratio:
        return [{
            "issue": "impossible_camera_std", "feature": key, "name": None,
            "value": max(std),
            "text": f"{key} has a pixel std of {max(std):.2g}, which its own "
            f"quantiles rule out ({ratio:.2g} of the q10-q90 spread; within an episode the least "
            "possible is 0.22). "
            "lerobot 0.4.0 to 0.5.1 overflowed on camera stds (lerobot #3697), and files written "
            f"then stay wrong. {CAMERA_NOTE}",
        }]  # fmt: skip
    if still:
        return [{
            "issue": "blank_camera_stats", "feature": key, "name": None, "value": max(std),
            "text": f"{key} has a pixel std of {max(std):.2g} in every channel: every frame "
            "looks the same, as a blank, covered or disconnected camera would. Look at a few "
            "frames before training.",
        }]  # fmt: skip
    return []


def _broken(key: str, st: dict, hint: str = "") -> list[dict]:
    out = []

    def add(name: str, value, why: str) -> None:
        text = f"{key} {name}: {why}{hint}. Recompute the dataset's stats."
        out.append({"issue": "bad_stats", "feature": key, "name": name, "value": value,
                    "text": text})  # fmt: skip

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


CHECKED = {
    "lerobot": "near-zero std #5289, features without stats #5719, NaN/Inf/negative std/min "
    "above max, equal quantiles, integer or bool policy features #5852, names #5551, stats shapes, "
    "one-frame episodes #5333, camera stats #3697, black cameras",
    "openpi": "near-zero std, NaN/Inf/negative std, q01 above or equal to q99, mean/std/q01/q99 "
    "lengths; trailing all-zero padding to the model's width is not a trap",
    "groot": "near-zero std, NaN/Inf/negative std/min above max (#795), q01 above or equal to "
    "q99, stats lengths, modality.json slices, one-frame episodes",
    # v2.1 stores no quantiles, so what needs them (equal quantiles, #3697) can't be checked
    "lerobot-v2.1": "near-zero std #5289, features without stats #5719, NaN/Inf/negative std/min "
    "above max, integer or bool policy features #5852, names #5551, stats shapes, one-frame "
    "episodes #5333, blank and black cameras",
    "groot-v2.1": "near-zero std, NaN/Inf/negative std/min above max (#795), stats lengths, "
    "modality.json slices, one-frame episodes",
}
WHAT = {"lerobot": "Metadata", "openpi": "Metadata (openpi norm_stats.json)",
        "groot": "Metadata (GR00T stats.json + modality.json)",
        "lerobot-v2.1": "Metadata (LeRobot v2.1, each episode's stats combined)",
        "groot-v2.1": "Metadata (GR00T modality.json, each episode's stats combined: no "
        "stats.json yet)"}  # fmt: skip


def sentence(findings: list[dict], stats_only: bool = False, fmt: str = "lerobot") -> str:
    if not findings:
        return f"{WHAT[fmt]}: no trap found (checked: {CHECKED[fmt]})." + (
            " The demos themselves were not loaded." if stats_only else ""
        )
    n = len(findings)
    return f"{WHAT[fmt]}: {n} problem{'s' * (n != 1)} to fix before training:"


# ---- format detection, OpenPI and Isaac-GR00T ----------------------------------------------


def audit_path(root: str) -> tuple[str, list[dict]]:
    """(format, findings) for a LeRobot dataset (folder or Hub id), an OpenPI norm_stats.json
    (the file or its folder) or an Isaac-GR00T dataset (meta/stats.json + meta/modality.json,
    or the two files side by side). The format ends in -v2.1 when there was no stats.json and the
    episodes' own stats were combined. Raises ValueError / OSError like load()."""
    p = Path(root)
    if p.is_file():
        data = _json(_read(p), root)
        if "norm_stats" in data or p.name == "norm_stats.json":
            return "openpi", audit_openpi(data)
        if p.name == "stats.json" and (p.parent / "modality.json").is_file():
            return _groot_folder(p.parent, root)
        raise ValueError(
            f"{root}: not a norm_stats.json (OpenPI) or a stats.json beside a modality.json "
            "(GR00T); for a LeRobot dataset give its folder"
        )
    if p.is_dir():
        if (p / "norm_stats.json").is_file():
            return "openpi", audit_openpi(_json(_read(p / "norm_stats.json"), root))
        for d in (p / "meta", p):
            if _is_groot(d):
                return _groot_folder(d, root)
    elif not p.exists() and (groot := _hub_groot(root)):
        return _judged("groot", audit_groot(*groot[:3]), groot[2], groot[3])
    info, stats, combined = _load(root)
    return _judged("lerobot", audit(info, stats), info, combined)


def _judged(fmt: str, found: list[dict], info: dict | None, combined: int) -> tuple[str, list]:
    """audit_path's answer. Stats combined from COMBINED episodes are marked as such, and are a
    finding of their own when info.json counts more episodes than that."""
    if not combined:
        return fmt, found
    total = (info or {}).get("total_episodes")
    if isinstance(total, int) and combined < total:
        found = [{
            "issue": "partial_stats", "feature": None, "name": None, "value": combined,
            "text": f"meta/{EPISODES} has stats for {combined} of the {total} episodes "
            "meta/info.json counts, so the rest were not checked, and lerobot's converter to v3.0 "
            "stops on it. Recompute the dataset's stats.",
        }, *found]  # fmt: skip
    return f"{fmt}-v2.1", found


def _is_groot(d: Path) -> bool:
    return (d / "modality.json").is_file() and any(
        (d / f).is_file() for f in ("stats.json", EPISODES)
    )


def _read(f: Path) -> str:
    return f.read_text()


def _groot_folder(d: Path, root: str) -> tuple[str, list[dict]]:
    stats, combined = _groot_stats(_folder_stats(d, root), root)
    modality = _json(_read(d / "modality.json"), f"{root}: modality.json")
    info = (
        _json(_read(d / "info.json"), f"{root}: info.json") if (d / "info.json").is_file() else None
    )
    return _judged("groot", audit_groot(stats, modality, info), info, combined)


def _lengths(key: str, st: dict, fields: tuple[str, ...]) -> list[dict]:
    n = {f: len(_flat(st[f])) for f in fields if st.get(f) is not None}
    if len(set(n.values())) <= 1:
        return []
    most = max(set(n.values()), key=list(n.values()).count)
    odd = next(f for f, k in n.items() if k != most)
    return [{
        "issue": "stats_shape_mismatch", "feature": key, "name": odd, "value": n[odd],
        "text": f"{key} {odd} has {n[odd]} values where the other stats have {most}: they "
        "belong to different versions of this feature. Recompute the stats.",
    }]  # fmt: skip


NEAR_ZERO_WHY = {
    "openpi": "openpi normalizes by (x - mean) / (std + 1e-6), so any small move becomes huge at "
    "inference, with no error. Recompute the stats on data where it moves, or drop the dimension.",
}


def _vector(key: str, st: dict, fmt: str) -> list[dict]:
    """Near-zero std and quantile traps of one stats entry, each index named key[i]."""
    std = _numbers(st.get("std") or [])
    labels = [f"{key}[{i}]" for i in range(len(std))]
    found, still = [], set()
    for name, s in zip(labels, std, strict=False):
        if math.isfinite(s) and 0 <= s < NEAR_ZERO_STD:
            still.add(name)
            found.append({
                "issue": "near_zero_std", "feature": key, "name": name, "value": s,
                "text": f"{_label(key, name)} has std {s:.3g}: it barely moves in the data. "
                + NEAR_ZERO_WHY[fmt],
            })  # fmt: skip
    qs = {k: st[k] for k in st if QUANTILE.fullmatch(k) and st[k] is not None}
    width = min((len(_flat(v)) for v in qs.values()), default=0)
    found.extend(_quantiles(key, qs, labels[:width] if width else labels, still, fmt))
    return found


def _groot_vector(
    kind: str, key: str, st: dict, labels: list[str], unread: frozenset[str]
) -> list[dict]:
    """The dimensions of one GR00T column (KEY, read as KIND) that carry no usable motion. GR00T
    never divides by a zero range: its normalizers mask such a dimension and give the model a
    fixed value for it (N1, N1.5, N1.6, N1.7). So a state that never moves is harmless, an action
    that never moves is one the policy can't move, and a tiny range or equal percentiles hide the
    motion there is."""
    col = {f: _numbers(st.get(f) or []) for f in GROOT_FIELDS}

    def one(f: str, i: int) -> float | None:
        v = col[f][i] if i < len(col[f]) else math.nan
        return v if math.isfinite(v) else None

    def same(f: str, g: str, i: int) -> bool | None:
        """Whether two stats are equal by GR00T's own test (numpy.isclose); None without both"""
        a, b = one(f, i), one(g, i)
        return None if a is None or b is None else abs(a - b) <= 1e-8 + 1e-5 * abs(a)

    found = []
    for i, name in enumerate(labels):
        std = one("std", i)
        if name in unread or std is None or std < 0:
            continue
        still, flat = same("min", "max", i), same("q01", "q99", i)
        if still is None:
            still = std == 0
        ends = one("q01", i), one("q99", i)
        narrow = None not in ends and 0 <= ends[1] - ends[0] < NEAR_ZERO_STD
        issue, value, text = "near_zero_std", std, ""
        if still and kind == "action":
            text = (
                f"{name} never moves in the data, so a policy can't move it: GR00T maps any "
                "output back to that one value. Fine if it should stay still; if not, record "
                "demos that move it."
            )
        elif still:
            continue
        elif flat:
            issue, value = "flat_quantiles", one("q01", i)
            lost = (
                "the policy can't make those moves"
                if kind == "action"
                else "the model never sees it move"
            )
            lo, hi = one("min", i), one("max", i)
            goes = "" if lo is None or hi is None else f", though it goes from {lo:.4g} to {hi:.4g}"
            text = (
                f"{name} has q01 = q99 = {value:.4g}{goes}: it moves in about 2% of the frames at "
                "most. Normalizing by percentiles (GR00T N1.7's default) treats it as "
                f"constant, so {lost}. Set use_percentiles to false if that motion matters."
            )
        elif std < NEAR_ZERO_STD or narrow:
            what = f"std {std:.3g}: it barely moves in the data"
            if std >= NEAR_ZERO_STD:
                issue, value = "flat_quantiles", one("q01", i)
                what = f"q01 {value:.6g} and q99 {one('q99', i):.6g}, next to no range"
            text = (
                f"{name} has {what}. GR00T stretches that tiny "
                "range over -1 to 1, so noise reads as full motion, and at inference a value just "
                "outside it is clipped to the end (N1.6 and later) or becomes huge (N1.5). Record "
                "data where it moves, or drop the dimension."
            )
        if text:
            found.append({"issue": issue, "feature": key, "name": name,
                          "value": value, "text": text})  # fmt: skip
    return found


def _unpad(st: dict) -> dict:
    """Drop the trailing dimensions whose every stat is exactly 0: openpi pads state and actions
    to the model's width (pi05_droid: 8 real dims, 32 stored), and padding is always 0, so
    normalizing it gives 0, not a blow-up."""
    cols = {f: _numbers(v) for f, v in st.items() if v is not None and f in ("mean", "std",
            "q01", "q99")}  # fmt: skip
    if not cols or len({len(c) for c in cols.values()}) != 1:
        return st
    end = len(next(iter(cols.values())))
    while end > 0 and all(c[end - 1] == 0.0 for c in cols.values()):
        end -= 1
    return {f: (c[:end] if f in cols else st[f]) for f, c in {**st, **cols}.items()}


def audit_openpi(data: dict) -> list[dict]:
    """Findings for an OpenPI norm_stats.json: {"norm_stats": {key: {mean, std, q01, q99}}}."""
    norm = data.get("norm_stats")
    if not isinstance(norm, dict) or not norm:
        raise ValueError("norm_stats.json has no norm_stats object (is this an OpenPI file?)")
    found = []
    for key, st in norm.items():
        if not isinstance(st, dict):
            text = f"{key}: its stats are not an object. Recompute the stats."
            found.append({"issue": "bad_stats", "feature": key, "name": None, "value": None,
                          "text": text})  # fmt: skip
            continue
        missing = [f for f in ("mean", "std") if st.get(f) is None]
        if missing:
            found.append({
                "issue": "missing_stats", "feature": key, "name": missing[0], "value": None,
                "text": f"{key} has no {' or '.join(missing)}: openpi's NormStats needs both, so "
                "loading these stats fails. Recompute the stats.",
            })  # fmt: skip
            continue
        found.extend(_lengths(key, st, ("mean", "std", "q01", "q99")))
        found.extend(_broken(key, {f: v for f, v in st.items() if v is not None}))
        found.extend(_vector(key, _unpad(st), "openpi"))
    return found


GROOT_COLUMN = {"state": "observation.state", "action": "action"}  # GR00T's own defaults
GROOT_FIELDS = ("mean", "std", "min", "max", "q01", "q99")


def audit_groot(stats: dict, modality: dict, info: dict | None = None) -> list[dict]:
    """Findings for an Isaac-GR00T dataset. GR00T normalizes state and action only (no image
    stats), each sliced into named parts by modality.json."""
    found = _episodes(info) if info else []
    seen = set()
    for kind, default in GROOT_COLUMN.items():
        groups = modality.get(kind)
        if not isinstance(groups, dict):
            continue
        by_col: dict[str, list] = {}
        for g, spec in groups.items():
            col = spec.get("original_key", default) if isinstance(spec, dict) else default
            by_col.setdefault(col, []).append((g, spec))
        for col, parts in by_col.items():
            st = stats.get(col)
            if not isinstance(st, dict):
                found.append({
                    "issue": "missing_stats", "feature": col, "name": None, "value": None,
                    "text": f"modality.json reads {kind} from {col}, which has no stats in "
                    "stats.json, so GR00T has nothing to normalize it with. Recompute the "
                    "dataset's stats.",
                })  # fmt: skip
                continue
            seen.add(col)
            width = len(_flat(st.get("mean", st.get("std", []))))
            labels = [f"{col}[{i}]" for i in range(width)]
            for g, spec in parts:
                lo = spec.get("start") if isinstance(spec, dict) else None
                hi = spec.get("end") if isinstance(spec, dict) else None
                ints = all(isinstance(v, int) and not isinstance(v, bool) for v in (lo, hi))
                if not (ints and 0 <= lo < hi <= width):
                    found.append({
                        "issue": "bad_modality_slice", "feature": col, "name": f"{kind}.{g}",
                        "value": [lo, hi],
                        "text": f"modality.json {kind}.{g} is start {lo!r}, end {hi!r}, but "
                        f"{col} has {width} values (needs 0 <= start < end <= {width}): GR00T "
                        "reads the wrong joints or an empty slice. Fix the start and end.",
                    })  # fmt: skip
                    continue
                for i in range(lo, hi):
                    labels[i] = f"{kind}.{g}[{i}]"
            found.extend(_lengths(col, st, GROOT_FIELDS))
            # GR00T reads only the slices, so a dimension outside them all is never normalized
            unread = frozenset(name for i, name in enumerate(labels) if name == f"{col}[{i}]")
            qs = {k: v for k, v in st.items() if QUANTILE.fullmatch(k) and v is not None}
            n = min((len(_flat(v)) for v in qs.values()), default=0)
            order = _quantiles(col, qs, labels[:n] if n <= width else labels, set())
            found.extend(f for f in order if f["issue"] == "bad_quantiles")
            found.extend(_groot_vector(kind, col, st, labels, unread))
    hint = " (GR00T #795: merging datasets can turn a constant dimension's std into NaN)"
    for key, st in stats.items():
        if isinstance(st, dict) and key not in INDEX_COLUMNS:
            found.extend(_broken(key, st, hint if key in seen else ""))
    return found


# ---- the action range a policy server's replies are held to (check-server --stats) ---------

SPREAD_STDS = 5  # with only mean and std: the range is taken as mean +- 5 std


def _bounds(st: dict, names: list[str] | None, fmt: str, cols: list[int] | None = None) -> dict:
    """Per-dimension (lo, hi) from one action column's stats: min/max, else q01/q99, else
    mean +- 5 std. COLS picks dimensions (GR00T's modality slices), in order."""

    def vals(f: str) -> list[float]:
        return [] if st.get(f) is None else _numbers(st[f])

    for lo_f, hi_f in (("min", "max"), ("q01", "q99")):
        lo, hi = vals(lo_f), vals(hi_f)
        if lo and len(lo) == len(hi):
            label = f"{lo_f}/{hi_f}"
            break
    else:
        mean, std = vals("mean"), vals("std")
        if not mean or len(mean) != len(std):
            raise ValueError("its action stats have no min/max, q01/q99 or mean and std")
        lo = [m - SPREAD_STDS * abs(d) for m, d in zip(mean, std, strict=True)]
        hi = [m + SPREAD_STDS * abs(d) for m, d in zip(mean, std, strict=True)]
        label = f"mean +- {SPREAD_STDS} std"
    if cols is not None:
        if any(i >= len(lo) for i in cols):
            raise ValueError("modality.json slices reach past the action stats")
        lo, hi = [lo[i] for i in cols], [hi[i] for i in cols]
    if not all(map(math.isfinite, lo + hi)):
        raise ValueError("its action stats hold NaN or Inf")
    names = names if names and len(names) == len(lo) else [f"action[{i}]" for i in range(len(lo))]
    return {"lo": lo, "hi": hi, "names": names, "format": fmt, "from": label}


def action_bounds(root: str) -> dict:
    """The training action range per dimension, for holding a policy server's actions to it:
    {lo, hi, names, format, from}. Reads what audit_path reads: a LeRobot dataset (folder or
    Hub id), an OpenPI norm_stats.json (its padding dropped) or a GR00T stats.json +
    modality.json (the action slices, in modality order: how the server joins its action
    parts). Raises ValueError when there are no usable action stats, OSError on a network
    failure."""
    p = Path(root)
    files = None
    if p.is_file() and ("norm_stats" in p.name):
        files = ("openpi", p)
    elif p.is_file() and p.name == "stats.json" and (p.parent / "modality.json").is_file():
        files = ("groot", p.parent)
    elif p.is_dir() and (p / "norm_stats.json").is_file():
        files = ("openpi", p / "norm_stats.json")
    elif p.is_dir():
        for d in (p / "meta", p):
            if _is_groot(d):
                files = ("groot", d)
                break
    if files and files[0] == "openpi":
        norm = _json(_read(files[1]), root).get("norm_stats")
        st = (norm or {}).get("actions", (norm or {}).get("action"))
        if not isinstance(st, dict):
            raise ValueError(f"{root}: no actions in norm_stats")
        return _bounds(_unpad(st), None, "openpi")
    groot = None
    if files:
        d = files[1]
        groot = (
            _groot_stats(_folder_stats(d, root), root)[0],
            _json(_read(d / "modality.json"), f"{root}: modality.json"),
        )
    elif not p.exists():
        groot = _hub_groot(root)
    if groot:
        stats, modality = groot[0], groot[1]
        groups = modality.get("action")
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f"{root}: modality.json has no action parts")
        parts, col = [], None
        for g, spec in groups.items():
            spec = spec if isinstance(spec, dict) else {}
            col = col or spec.get("original_key", GROOT_COLUMN["action"])
            lo, hi = spec.get("start"), spec.get("end")
            if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo < hi):
                raise ValueError(f"{root}: modality.json action.{g} has no usable start and end")
            parts.append((str(g), list(range(lo, hi))))
        st = stats.get(col)
        if not isinstance(st, dict):
            raise ValueError(f"{root}: stats.json has no stats for {col}")
        cols = [i for _, c in parts for i in c]
        names = [f"action.{g}[{i}]" for g, c in parts for i in c]
        out = _bounds(st, names, "groot", cols)
        # per action part, so the check can follow the keys a server actually sends
        at = 0
        out["parts"] = []
        for g, c in parts:
            k = slice(at, at + len(c))
            out["parts"].append({"key": g, "lo": out["lo"][k], "hi": out["hi"][k],
                                 "names": out["names"][k]})  # fmt: skip
            at += len(c)
        return out
    if p.is_file():
        raise ValueError(f"{root}: not a norm_stats.json or a GR00T stats.json; for a LeRobot "
                         "dataset give its folder")  # fmt: skip
    info, stats = load(root)
    st = stats.get("action")
    if not isinstance(st, dict):
        raise ValueError(f"{root}: stats.json has no action stats")
    spec = (info.get("features") or {}).get("action") or {}
    raw = spec.get("names")
    names = raw if isinstance(raw, list) and all(isinstance(n, str) for n in raw) else None
    return _bounds(st, names, "lerobot")

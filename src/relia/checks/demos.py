"""Check a set of demonstrations before training on them: would a policy learn the wrong thing?

Two checks, each from a failure we traced to the demos themselves on the simulated SO-101:

- **Contradictions.** Demos whose first camera frames look nearly the same but whose actions
  differ by a lot (90 degrees on a joint, or half the gripper's travel) teach a policy to
  average opposite moves. Our scripted teacher gripped a square box with the wrist turned up to
  ~300 degrees apart for the same view; ACT averaged them and closed the gripper in mid-air.
  Fixing the demos took it from 22% to 68% with no other change. The check does what such a
  policy does: it averages each demo's most similar demos and counts the demos that end up
  more than half a jump from that average. (Comparing each demo with its single nearest
  neighbour missed a dense set: there the neighbour is usually on the same side of the flip,
  and 300 demos that cost a policy 18 points passed.) Demos are compared by progress, not by
  clock: each look-alike is time-warped onto the demo first, so a person who pauses before
  gripping isn't read as gripping somewhere else. (Comparing by clock flagged the gripper in 18%
  of one public SO-101 teleop set whose demos ran 468 to 2911 steps.)
- **Ending mid-motion.** Demos that stop while the arm is still moving (recording cut at a
  success check, say) never show the end of the move. Ours stopped as the box crossed the 5 cm
  success line; the policy learned to lift to about 5 cm, and 8 of its 22 failures held the
  box a few millimetres short.

Pure numpy: the caller passes each demo's first frame and its actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JUMP_DEG = 90.0  # a joint differing this much between two near-identical scenes
JUMP_GRIPPER = 50.0  # gripper.pos runs 0..100
ALIKE = 5  # a demo's look-alikes: the demos with the most similar first frames
MIN_DEMOS = ALIKE + 1  # fewer demos than this can't show a contradiction
CONTRADICTION_SHARE = 0.1  # flag a joint when this share of demos sits far from its look-alikes
MOVING = 0.5  # last steps still moving at half the demo's typical speed
MOVING_SHARE = 0.5
# The far demos are ranked by distance from their look-alikes, which is not the same as being the
# odd one out: on a sim set with a known second grip, about half the listed ones were not it.
EPISODES_NOTE = (
    "Episodes listed as far from their look-alikes are where to look first, not a list to "
    "delete: on a sim set with a known second grip, 22 of the 45 listed were that grip, and 15 "
    "of the 37 that took it were not listed (finding 15)."
)
# A range end moving this far between two datasets is named in compare: corrections recorded
# off to one side widen a joint's range without adding contradictions or cut-off endings.
SHIFT_DEG = 10.0
SHIFT_GRIPPER = 15.0
# min and max grow with every episode, so two random halves of one collection move a range end
# past 10 degrees most of the time (87 of 120 splits of six public SO-101 sets). A shift is
# called clear only when random splits of the pooled episodes rarely move it that far: 3 of
# those 120 splits were (2.5%, 95% interval 0.9-7.1%).
SHIFT_P = 0.01
SHIFT_PERMS = 2000
SMALL_SCALE = 3.5  # joints never past this: radians or normalized units, not degrees


@dataclass
class Demo:
    first_frame: np.ndarray  # any image array; compared after downsampling
    actions: np.ndarray  # (steps, joints)


@dataclass
class JointCheck:
    name: str
    share: float  # share of demos more than half a jump from their look-alikes' average
    worst: float  # largest gap between a demo and one of its look-alikes
    pair: tuple[int, int]  # the demos with that gap
    episodes: tuple[int, ...] = ()  # the demos far from their look-alikes, farthest first
    span: tuple[float, float] = (float("nan"), float("nan"))  # every action step, min and max
    core_span: tuple[float, float] = (float("nan"), float("nan"))  # 5th and 95th percentiles
    episode_spans: tuple[tuple[float, float], ...] = ()  # each demo's min and max


@dataclass
class Checked:
    n: int
    alike: int  # look-alikes each demo is compared with
    joints: list[JointCheck]
    contradictory: list[JointCheck]
    ends_moving: float  # share of demos still moving in their last steps
    lengths: tuple[int, int]
    sentence: str
    units_note: str = ""  # set when the joints don't look like degrees
    moving_episodes: tuple[int, ...] = ()  # demos still moving at the end, fastest first
    moving_at_max_length: int = 0  # of those, how many stop at the longest demo's step count


def action_names(names, width: int) -> list[str]:
    """The action's joint names from LeRobot metadata: a flat list, a dict of lists (e.g.
    {"motors": [...]}), or nothing. Falls back to joint_0.. when they don't match the width."""
    if isinstance(names, dict):
        names = [n for v in names.values() if isinstance(v, list | tuple) for n in v]
    if isinstance(names, list | tuple) and len(names) == 1 and isinstance(names[0], list | tuple):
        names = names[0]  # [["kLeftShoulderPitch", ...]], as Unitree's converter writes them
    if isinstance(names, list | tuple) and len(names) == width:
        return [str(n) for n in names]
    return [f"joint_{j}" for j in range(width)]


def units_note(demos: list[Demo], names: list[str]) -> str:
    """A warning when most joints (gripper aside) never pass SMALL_SCALE: the jump threshold is
    in degrees, so radians or [-1, 1] actions could never trip it. Judged per joint, so an
    unnamed gripper running 0..100 doesn't hide radian arm joints."""
    cols = [j for j, n in enumerate(names) if "gripper" not in n]
    if not cols:
        return ""
    acts = np.concatenate([np.asarray(d.actions, dtype=np.float32)[:, cols] for d in demos])
    peaks = np.abs(acts).max(0)
    small = peaks <= SMALL_SCALE
    if small.sum() * 2 < len(cols):
        return ""
    peak = float(peaks[small].max())
    return (
        f"{int(small.sum())} of {len(cols)} joints never go past {peak:.2f}: they look like "
        f"radians or normalized units, not degrees, so the {JUMP_DEG:.0f}-degree contradiction "
        "check can't fire here."
    )


def _features(frames: list[np.ndarray], size: int = 4) -> np.ndarray:
    out = []
    for f in frames:
        a = np.asarray(f, dtype=np.float32)
        if a.ndim == 3 and a.shape[0] in (1, 3):  # channels first
            a = a.mean(0)
        elif a.ndim == 3:
            a = a.mean(2)
        h, w = (a.shape[0] // size) * size, (a.shape[1] // size) * size
        out.append(a[:h, :w].reshape(h // size, size, w // size, size).mean((1, 3)).ravel())
    x = np.stack(out)
    return x - x.mean(0)  # what differs between scenes, not the shared background


def _resample(a: np.ndarray, n: int = 20) -> np.ndarray:
    t = np.linspace(0, len(a) - 1, n)
    return np.stack([np.interp(t, np.arange(len(a)), a[:, j]) for j in range(a.shape[1])], 1)


def _warp(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Path b laid onto path a's timeline by dynamic time warping (each point of a gets the mean
    of the points of b matched to it). Joints are divided by `scale` for the matching, so one
    joint with a large range doesn't decide the alignment alone."""
    cost = np.abs(a[:, None] / scale - b[None] / scale).sum(2)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
    out, count = np.zeros_like(a), np.zeros(n)
    i, j = n, m
    while i > 0 and j > 0:
        out[i - 1] += b[j - 1]
        count[i - 1] += 1
        step = int(np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]))
        i, j = (i - 1, j - 1) if step == 0 else (i - 1, j) if step == 1 else (i, j - 1)
    return out / count[:, None]


def check(demos: list[Demo], names: list[str]) -> Checked:
    if len(demos) < 3:
        raise ValueError("need at least 3 demos to compare")
    x = _features([d.first_frame for d in demos])
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    k = min(ALIKE, len(demos) - 1)
    alike = np.argsort(dist, 1)[:, :k]  # (demos, k)
    paths = np.stack([_resample(np.asarray(d.actions, dtype=np.float32)) for d in demos])
    # each look-alike warped onto the demo's progress: the same move at another pace lines up
    scale = np.maximum(paths.reshape(-1, paths.shape[2]).std(0), 1.0)
    warped = np.stack(
        [[_warp(paths[i], paths[j], scale) for j in alike[i]] for i in range(len(paths))]
    )
    # what a policy that averages look-alikes would do, and how far each demo is from it
    off = np.abs(paths - warped.mean(1)).mean(1)  # (demos, joints), along the path
    gaps = np.abs(paths[:, None] - warped).max(2)  # (demos, k, joints)
    acts = [np.asarray(d.actions, dtype=np.float64) for d in demos]
    raw = np.concatenate(acts)
    joints = []
    for j, name in enumerate(names if len(demos) >= MIN_DEMOS else []):
        limit = JUMP_GRIPPER if "gripper" in name else JUMP_DEG
        a, b = np.unravel_index(int(gaps[:, :, j].argmax()), gaps.shape[:2])
        far = np.flatnonzero(off[:, j] > limit / 2)
        far = tuple(int(i) for i in far[np.argsort(-off[far, j], kind="stable")])
        share = len(far) / len(demos)
        pair = (int(a), int(alike[a, b]))
        span = (float(raw[:, j].min()), float(raw[:, j].max()))
        p05, p95 = (float(v) for v in np.percentile(raw[:, j], [5, 95]))
        each = tuple((float(x[:, j].min()), float(x[:, j].max())) for x in acts)
        joints.append(
            JointCheck(name, share, float(gaps[a, b, j]), pair, far, span, (p05, p95), each)
        )
    bad = [jc for jc in joints if jc.share >= CONTRADICTION_SHARE]
    moving, ratio = [], []
    for d in demos:
        speed = np.abs(np.diff(np.asarray(d.actions, dtype=np.float32), axis=0)).sum(1)
        typical = np.median(speed[speed > 1e-6]) if (speed > 1e-6).any() else 0.0
        ratio.append(float(speed[-3:].mean() / typical) if typical > 0 else 0.0)
        moving.append(typical > 0 and ratio[-1] > MOVING)
    ends = float(np.mean(moving))
    cut = tuple(sorted((i for i, m in enumerate(moving) if m), key=lambda i: -ratio[i]))
    lengths = (min(len(d.actions) for d in demos), max(len(d.actions) for d in demos))
    at_max = sum(len(demos[i].actions) == lengths[1] for i in cut)
    parts = []
    if bad:
        parts.append(
            "Contradictory demos: "
            + "; ".join(
                f"{jc.name} in {jc.share:.0%} of {len(demos)} demos is far from the average of "
                f"their look-alikes (two look-alikes differ by up to {jc.worst:.0f}: demos "
                f"{jc.pair[0]} and {jc.pair[1]}; farthest: episodes {_first(jc.episodes)})"
                for jc in bad
            )
            + ". A policy that predicts one action (ACT) averages such demos: make the "
            "demonstrator choose one way. If both ways are right (a symmetric object), more demos "
            "may not help and can make it worse; train a policy that commits to one of several "
            "(diffusion) instead. " + EPISODES_NOTE
        )
    timer = at_max >= 2 and 2 * at_max >= len(cut)  # one demo is no pattern
    if ends < MOVING_SHARE and timer:  # too few to block on, but they share one cause
        capped = sorted(i for i in cut if len(demos[i].actions) == lengths[1])
        parts.append(
            f"{_count(ends, len(demos))} demos end while the arm is still moving, {at_max} of "
            f"them at exactly {lengths[1]} steps, the longest any demo runs: a recording time "
            "limit (lerobot-record's --dataset.episode_time_s) likely cut them (episodes "
            f"{_first(capped)}); raise it, or leave those episodes out."
        )
    if ends >= MOVING_SHARE:
        parts.append(
            f"{ends:.0%} of demos end while the arm is still moving (fastest: episodes "
            f"{_first(cut)}): the policy never sees the end of the move. Keep recording until "
            "the motion settles."
            + (
                f" {at_max} of {len(cut)} cut-off demos stop at exactly {lengths[1]} steps, the "
                f"longest any demo runs: a {lengths[1]}-step ceiling looks like a recording time "
                "limit (lerobot-record's --dataset.episode_time_s); raise it."
                if timer
                else ""
            )
        )
    note = units_note(demos, names)
    if note:
        parts.insert(0, note)
    found = "cut-off endings" if note else "contradictions or cut-off endings"
    if (not parts or parts == [note]) and cut:  # below half, no shared ceiling: count them
        moving_text = (
            f"{_count(ends, len(demos))} demos end while the arm is still moving, fewer than the "
            f"half at which check-demos exits 1 (episodes {_first(cut)})."
        )
        if note:  # the units note replaces the contradiction check
            parts.append(moving_text)
        else:
            parts.append(
                f"No contradictions found in {len(demos)} demos (lengths {lengths[0]} to "
                f"{lengths[1]} steps); {moving_text}"
            )
    if not parts or parts == [note]:
        parts.append(
            f"No {found} found in {len(demos)} demos (lengths {lengths[0]} to {lengths[1]} steps)."
        )
    return Checked(len(demos), k, joints, bad, ends, lengths, " ".join(parts), note, cut, at_max)


def _first(episodes: tuple[int, ...], k: int = 5) -> str:
    """Up to `k` episode indices, worst first, to open in a dataset viewer."""
    more = f" and {len(episodes) - k} more" if len(episodes) > k else ""
    return ", ".join(map(str, episodes[:k])) + more


def _count(share: float, n: int) -> str:
    """k/n with its 95% interval: a share of demos is a rate like any other."""
    from relia.core.stats import wilson

    k = round(share * n)
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({lo:.0%}-{hi:.0%})"


def joint_table(r: Checked) -> str:
    """Every joint's contradiction share as k/n with its interval, flagged or not, and the share
    ending mid-motion: the numbers to compare when cleaning or re-recording demos (finding 15)."""
    if not r.joints:
        return f"  per-joint shares: too few demos ({r.n}; need {MIN_DEMOS})"
    w = max(len(n) for n in [*(jc.name for jc in r.joints), "ending mid-motion"])
    lines = [
        f"  {jc.name:<{w}}  {_count(jc.share, r.n):<16}  look-alikes differ by up to {jc.worst:.0f}"
        + f"  range {jc.span[0]:.0f} to {jc.span[1]:.0f}"
        + ("  flagged" if jc.share >= CONTRADICTION_SHARE else "")
        + (f"  (episodes {_first(jc.episodes)})" if jc.episodes else "")
        for jc in r.joints
    ]
    lo, hi = r.lengths
    lines.append(
        f"  {'ending mid-motion':<{w}}  {_count(r.ends_moving, r.n)}"
        + (f"  (episodes {_first(r.moving_episodes)})" if r.moving_episodes else "")
        + (f"  all {hi} steps" if lo == hi else f"  lengths {lo}-{hi} steps")
    )
    if any(jc.episodes for jc in r.joints) and EPISODES_NOTE not in r.sentence:  # said once
        lines.append(f"  {EPISODES_NOTE}")
    return "\n".join(lines)


def _keep_side(x: float) -> float:
    """Points to one decimal, except an end that would round to 0.0 keeps one significant digit,
    so the JSON and the text still say which side of zero it is on."""
    r = round(x, 1)
    return r if r or not x else float(f"{x:.1g}")


def changes(a: Checked, b: Checked, names: tuple[str, str] = ("A", "B")) -> list[dict]:
    """Each joint, and ending mid-motion, from `a` to `b`: demos far from their look-alikes as
    counts, the change in points with its 95% interval (Newcombe, demos taken as independent),
    and whether it is clear. Refuses datasets whose joints differ, since they would not line up."""
    from relia.core.stats import newcombe_diff

    ja, jb = [j.name for j in a.joints], [j.name for j in b.joints]
    if not ja or not jb:
        short = names[0] if not ja else names[1]
        raise ValueError(f"{short} has too few demos to compare joints (need {MIN_DEMOS})")
    if ja != jb:
        only = [n for n in ja if n not in jb] + [n for n in jb if n not in ja]
        raise ValueError(
            f"{names[0]} and {names[1]} have different joints ({', '.join(only or ja)} differ "
            "in name or order); compare datasets of one robot and task"
        )
    pairs = [(x.name, x.share, y.share) for x, y in zip(a.joints, b.joints, strict=True)]
    out = []
    for name, sa, sb in [*pairs, ("ending mid-motion", a.ends_moving, b.ends_moving)]:
        ka, kb = round(sa * a.n), round(sb * b.n)
        lo, hi = newcombe_diff(ka, a.n, kb, b.n)
        verdict = "clearly more" if lo > 0 else "clearly fewer" if hi < 0 else "no clear change"
        out.append(
            {"name": name, "far_a": ka, "n_a": a.n, "far_b": kb, "n_b": b.n,
             "points": round(100 * (kb / b.n - ka / a.n), 1),
             "interval": [_keep_side(100 * lo), _keep_side(100 * hi)],
             "verdict": verdict}
        )  # fmt: skip
    return out


def _range_move(lo: np.ndarray, hi: np.ndarray, na: int) -> np.ndarray:
    """How far a range end moves from the first `na` episodes to the rest, for each row of
    episode orders (lo, hi: (orders, episodes))."""
    return np.maximum(
        np.abs(lo[:, :na].min(1) - lo[:, na:].min(1)), np.abs(hi[:, :na].max(1) - hi[:, na:].max(1))
    )


def range_shifts(a: Checked, b: Checked, seed: int = 0) -> list[dict]:
    """Joints whose action range moved from `a` to `b` by more than SHIFT_DEG (gripper:
    SHIFT_GRIPPER) at either end: a new batch recorded outside the first one's workspace, which
    the contradiction and cut-off checks don't see. Ranges are min and max over every step.
    `p` is the share of random splits of the pooled episodes (same sizes) that move a range end
    at least as far; `clear` when it is under SHIFT_P."""
    out = []
    rng = np.random.default_rng(seed)
    for x, y in zip(a.joints, b.joints, strict=False):
        limit = SHIFT_GRIPPER if "gripper" in x.name else SHIFT_DEG
        if max(abs(y.span[0] - x.span[0]), abs(y.span[1] - x.span[1])) > limit:
            if not x.episode_spans or not y.episode_spans:  # built without per-demo spans
                out.append({"name": x.name, "a": list(x.span), "b": list(y.span),
                            "episodes": [], "p": float("nan"), "clear": False})  # fmt: skip
                continue
            spans = np.array([*x.episode_spans, *y.episode_spans])
            na = len(x.episode_spans)
            orders = np.stack([rng.permutation(len(spans)) for _ in range(SHIFT_PERMS)])
            seen = _range_move(spans[None, :, 0], spans[None, :, 1], na)[0]
            null = _range_move(spans[orders, 0], spans[orders, 1], na)
            p = float((1 + (null >= seen - 1e-9).sum()) / (SHIFT_PERMS + 1))
            # b's demos past a's range by more than the limit, farthest first
            past = [max(x.span[0] - lo, hi - x.span[1]) for lo, hi in y.episode_spans]
            eps = [i for i in np.argsort([-p for p in past], kind="stable") if past[i] > limit]
            out.append({"name": x.name, "a": list(x.span), "b": list(y.span),
                        "episodes": [int(i) for i in eps],
                        "p": p, "clear": p < SHIFT_P})  # fmt: skip
    return out


def compare(a: Checked, b: Checked, names: tuple[str, str] = ("A", "B")) -> str:
    """Two datasets of one task, joint by joint, as text (see `changes`)."""
    from relia.core.stats import signed_points

    rows = changes(a, b, names)
    w = max(len(c["name"]) for c in rows)
    lines = [f"{names[0]} ({a.n} demos) -> {names[1]} ({b.n} demos), demos far from look-alikes:"]
    lines += [
        f"  {c['name']:<{w}}  {c['far_a']}/{c['n_a']} -> {c['far_b']}/{c['n_b']}  "
        f"{signed_points(c['points'] / 100)} pts ({signed_points(c['interval'][0] / 100)} to "
        f"{signed_points(c['interval'][1] / 100)}), "
        f"{c['verdict']}"
        for c in rows
    ]
    lines.append(
        f"  lengths {a.lengths[0]}-{a.lengths[1]} -> {b.lengths[0]}-{b.lengths[1]} steps. "
        "Compare the shares, not the flags: a task with natural variation can flag both."
    )
    for s in range_shifts(a, b):
        (alo, ahi), (blo, bhi) = s["a"], s["b"]
        what = (
            f"{names[1]} reaches outside {names[0]}'s range: check those episodes were meant"
            if blo < alo or bhi > ahi
            else f"{names[1]} covers less of {names[0]}'s range"
        )
        eps = f" (episodes {_first(tuple(s['episodes']))})" if s["episodes"] else ""
        odds = (
            "no per-demo ranges to test against spread"
            if s["p"] != s["p"]  # NaN: built without per-demo spans
            else f"random splits of these {a.n + b.n} demos move it this far in {s['p']:.1%} of "
            f"{SHIFT_PERMS}: "
            + ("a clear shift" if s["clear"] else "as likely spread across demos as a shift")
        )
        lines.append(
            f"  {s['name']} range {alo:.0f} to {ahi:.0f} -> {blo:.0f} to {bhi:.0f}: {what}{eps}; "
            + odds
        )
    if bool(a.units_note) != bool(b.units_note):
        lines.append(
            f"  Only {names[0] if a.units_note else names[1]} gets a units warning: "
            "the two may record joints in different units."
        )
    return "\n".join(lines)


def to_dict(r: Checked) -> dict:
    """The check as plain data for scripts (`check-demos --json`): every share with its count and
    95% interval, and the episode indices behind each, worst first."""
    from relia.core.stats import wilson

    def share(s: float) -> dict:
        k = round(s * r.n)
        return {"share": s, "far": k, "interval": list(wilson(k, r.n))}

    return {
        "n": r.n,
        "alike": r.alike,
        "lengths": list(r.lengths),
        "units_note": r.units_note,
        "ends_moving": r.ends_moving,
        "moving": round(r.ends_moving * r.n),
        "moving_interval": list(wilson(round(r.ends_moving * r.n), r.n)),
        "moving_episodes": list(r.moving_episodes),
        "moving_at_max_length": r.moving_at_max_length,
        "joints": [
            {
                "name": j.name,
                **share(j.share),
                "worst": j.worst,
                "pair": list(j.pair),
                "episodes": list(j.episodes),
                "flagged": j.share >= CONTRADICTION_SHARE,
                "range": list(j.span),
                "p05_p95": list(j.core_span),
            }
            for j in r.joints
        ],
        "episodes_note": EPISODES_NOTE if any(j.episodes for j in r.joints) else None,
        "sentence": r.sentence,
    }

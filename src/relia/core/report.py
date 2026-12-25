"""One self-contained HTML reliability report from stored episode rows.

Answers, in this order: how reliable is it (with honest intervals), what breaks it (a stress curve
and breaking point per axis), how does it fail (taxonomy with clips), is the other policy better
(paired verdicts), and how many trials would a sharper answer take. Every number is re-derived from
the rows, so the report can always be rebuilt from `episodes.jsonl`.
"""

from __future__ import annotations

import base64
import html
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from relia.core import store
from relia.core.axes import axis_description, axis_label
from relia.core.completeness import completeness
from relia.core.demo import is_synthetic, notices
from relia.core.setup import differences as setup_differences
from relia.core.stats import (
    NO_SPREAD_MIN,
    _mean_ci,
    clustered_paired,
    compare,
    compare_scores,
    newcombe_paired,
    no_spread,
    norm_ppf,
    repeats,
    score_diff,
    sequential_paired,
    signed_points,
    trials_for_margin,
    trials_needed,
    wilson,
)
from relia.core.taxonomy import label_source, rule_task
from relia.core.taxonomy import labels as task_labels
from relia.core.ui import page

MAX_CLIP_BYTES = 1_500_000  # embed small clips only, so the report stays one shareable file


@dataclass
class Rate:
    k: int
    n: int

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return wilson(self.k, self.n)

    def text(self) -> str:
        lo, hi = self.ci
        return f"{self.p * 100:.0f}% · {lo * 100:.0f}–{hi * 100:.0f} · n={self.n}"


def rate(eps: list[store.Episode]) -> Rate:
    return Rate(sum(e.success for e in eps), len(eps))


@dataclass(frozen=True)
class Score:
    """Mean partial credit in [0, 1] of some episodes (store.score: the recorded score, else 1 or
    0 by success), its 95% Student-t interval (None under 2 episodes), and how many rows recorded
    no score."""

    mean: float | None
    ci: tuple[float, float] | None
    n: int
    no_score: int

    def text(self) -> str:
        if not self.n:
            return "no baseline rows"
        if self.ci is None:
            return f"{self.mean:.2f} · n={self.n}"
        return f"{self.mean:.2f} · 95% {self.ci[0]:.2f}–{self.ci[1]:.2f} · n={self.n}"


def mean_score(eps: list[store.Episode]) -> Score:
    xs = [store.score(e) for e in eps]
    missing = sum(e.score is None for e in eps)
    if not xs:
        return Score(None, None, 0, missing)
    m, half, _ = _mean_ci(xs)
    ci = (max(0.0, m - half), min(1.0, m + half)) if len(xs) > 1 else None
    return Score(m, ci, len(xs), missing)


def score_notes(runs) -> list[str]:
    """--metric score: per run with rows that record no score, how they count."""
    return [
        f"{s.no_score} of {eps[0].run}'s rows record no score: they count as 1 for a success "
        "and 0 for a failure"
        for eps in runs.values()
        if (s := mean_score(eps)).no_score
    ]


def score_verdict(ca: list[store.Episode], cb: list[store.Episode], names: tuple[str, str]):
    """Two runs' episodes of one cell compared on mean score, paired by slot as `compare` does;
    with whether they were paired."""
    oa, ob, paired = pair(ca, cb, value=store.score)
    clusters = starts(ca, cb) if paired else None
    return compare_scores(oa, ob, paired=paired, names=names, clusters=clusters), paired, oa, ob


def cells(eps: list[store.Episode]) -> dict[tuple[str, float], list[store.Episode]]:
    out: dict[tuple[str, float], list[store.Episode]] = defaultdict(list)
    for e in eps:
        out[e.cell].append(e)
    return out


def cell_name(axis: str, severity: float) -> str:
    return "baseline" if axis == "baseline" else f"{axis_label(axis)} {severity:g}"


def shared_cells(ca: dict, cb: dict) -> list[tuple[str, float]]:
    """Cells both runs have, baseline first."""
    return sorted(set(ca) & set(cb), key=lambda k: (k[0] != "baseline", k))


def by_task(runs: dict[Path, list[store.Episode]]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for f, eps in runs.items():
        out[eps[0].task].append(f)
    return out


def breaking_point(base: Rate, curve: list[tuple[float, Rate]]) -> float | None:
    """Lowest severity whose whole interval sits below the baseline's interval (a clear drop)."""
    for sev, r in sorted(curve):
        if r.n and r.ci[1] < base.ci[0]:
            return sev
    return None


def paired_outcomes(
    a: list[store.Episode],
    b: list[store.Episode],
    axis: str,
    severity: float,
    min_share: float = 0.8,
    value=None,
) -> tuple[list, list, bool]:
    """Outcomes of the same cell for two runs, paired by seed when both ran the same seeds.
    VALUE picks what each row contributes (default its success; store.score for partial credit)."""
    key = store.cell_key(axis, severity)
    cell_a, cell_b = [e for e in a if e.cell == key], [e for e in b if e.cell == key]
    return pair(cell_a, cell_b, min_share, value)


def pair(
    a: list[store.Episode], b: list[store.Episode], min_share: float = 0.8, value=None
) -> tuple[list, list, bool]:
    """Outcomes of one cell's episodes from two runs, paired by slot (task, seed, placement) when those match.

    Paired when the shared slots are at least `min_share` of the larger run (0: any overlap).
    The task is in the key because a suite (LIBERO) runs every task on the same seeds."""
    value = value or (lambda e: e.success)
    ca = {e.slot: value(e) for e in a}
    cb = {e.slot: value(e) for e in b}
    shared = sorted(set(ca) & set(cb))
    if shared and len(shared) >= min_share * max(len(ca), len(cb)):
        return [ca[s] for s in shared], [cb[s] for s in shared], True
    return list(ca.values()), list(cb.values()), False


def starts(a: list[store.Episode], b: list[store.Episode], min_share: float = 0.8) -> list | None:
    """Each pair's (task, starting state), in `pair`'s order; None when the runs aren't paired
    or a row doesn't record its starting state (only LIBERO imports do)."""
    sa = {e.slot: e.params.get("start") for e in a}
    kb = {e.slot for e in b}
    shared = sorted(set(sa) & kb)
    if not shared or len(shared) < min_share * max(len(sa), len(kb)):
        return None
    if any(sa[k] is None for k in shared):
        return None
    return [(k[0], sa[k]) for k in shared]


def paired_starts(
    a: list[store.Episode],
    b: list[store.Episode],
    axis: str,
    severity: float,
    min_share: float = 0.8,
) -> list | None:
    """`starts` for one cell, matching `paired_outcomes`."""
    key = store.cell_key(axis, severity)
    return starts([e for e in a if e.cell == key], [e for e in b if e.cell == key], min_share)


def distinct_prefix(eps: list[store.Episode]) -> int:
    """How many leading episodes come before the first that replays a starting state already
    seen (same task and `params["start"]`); rows that record no starting state never repeat."""
    seen = set()
    for i, e in enumerate(eps):
        start = e.params.get("start")
        if start is not None:
            if (e.task, start) in seen:
                return i
            seen.add((e.task, start))
    return len(eps)


def seed_order_pairs(
    a: list[store.Episode], b: list[store.Episode], value=None
) -> tuple[list, list, int]:
    """Outcomes both runs share, seed by seed and each seed across every task: the order a live
    race adds them, so a sequential test replayed on stored rows replays that race. Stops at the
    first pair that replays a starting state (the test needs independent pairs); the third value
    is how many pairs there were in all."""
    value = value or (lambda e: e.success)
    ca = {e.slot: e for e in a}
    cb = {e.slot: value(e) for e in b}
    shared = sorted(set(ca) & set(cb), key=lambda k: (k[1], k[0]))
    k = distinct_prefix([ca[s] for s in shared])
    return [value(ca[s]) for s in shared[:k]], [cb[s] for s in shared[:k]], len(shared)


def _html_code(text: str) -> str:
    """Plain text for HTML, with `backtick spans` (written for the terminal) set as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text))


def repeat_note(used: int, total: int) -> str:
    """Said when a sequential test had to stop counting at a replayed starting state."""
    return (
        f"Only the first {used} of the {total} pairs count: the rest replay starting states "
        "(the seed doesn't pick LIBERO's), so they add no independent evidence."
    )


@dataclass
class TaskRow:
    task: str
    n: int  # paired episodes on this task
    a_ok: int
    b_ok: int
    lo: float  # B minus A, family-wise interval over every task
    hi: float
    verdict: str  # "B better" | "A better" | "can't tell"


def per_task_verdicts(
    a: list[store.Episode], b: list[store.Episode], alpha: float = 0.05
) -> list[TaskRow]:
    """Baseline outcomes paired per task, with intervals corrected for testing every task at once
    (Bonferroni, as the gate does): a suite's total can hide tasks a change didn't touch."""
    key = ("baseline", 0.0)
    ca = {(e.task, e.seed): e.success for e in a if e.cell == key}
    cb = {(e.task, e.seed): e.success for e in b if e.cell == key}
    sa = {(e.task, e.seed): e.params.get("start") for e in a if e.cell == key}
    shared = set(ca) & set(cb)
    tasks = sorted({t for t, _ in shared})
    if not tasks:
        return []
    z = norm_ppf(1 - alpha / (2 * len(tasks)))
    rows = []
    for t in tasks:
        ks = [k for k in shared if k[0] == t]
        x, y = [ca[k] for k in ks], [cb[k] for k in ks]
        both = sum(p and q for p, q in zip(x, y, strict=True))
        only_a = sum(p and not q for p, q in zip(x, y, strict=True))
        only_b = sum(q and not p for p, q in zip(x, y, strict=True))
        lo, hi = newcombe_paired(both, only_a, only_b, len(ks) - both - only_a - only_b, z=z)
        clusters = [sa[k] for k in ks]
        if None not in clusters and repeats(clusters):
            lo, hi, _ = clustered_paired(x, y, clusters, z=z)
        verdict = "B better" if lo > 0 else "A better" if hi < 0 else "can't tell"
        rows.append(TaskRow(t, len(ks), sum(x), sum(y), lo, hi, verdict))
    return rows


@dataclass
class TaskScore:
    task: str
    n: int  # paired episodes on this task
    mean_a: float
    mean_b: float
    diff: float
    lo: float  # B minus A, family-wise interval over every task
    hi: float
    verdict: str  # "B better" | "A better" | "can't tell"
    note: str | None  # why too few episodes can't be judged, else None


def per_task_scores(
    a: list[store.Episode], b: list[store.Episode], alpha: float = 0.05
) -> list[TaskScore]:
    """`per_task_verdicts` on mean partial credit in [0, 1] (store.score): Student's t on each
    task's paired differences, corrected for testing every task at once (Bonferroni)."""
    key = ("baseline", 0.0)
    ca, cb = ({e.slot: e for e in run if e.cell == key} for run in (a, b))
    shared: dict[str, list[tuple]] = {}
    for slot in sorted(set(ca) & set(cb)):
        shared.setdefault(slot[0], []).append(slot)
    out = []
    for task, slots in shared.items():
        x, y = [store.score(ca[s]) for s in slots], [store.score(cb[s]) for s in slots]
        n, ma, mb = len(slots), sum(x) / len(slots), sum(y) / len(slots)
        if n < 2:
            note = f"1 episode has no spread to measure (at least {NO_SPREAD_MIN} are needed)"
            out.append(TaskScore(task, n, ma, mb, mb - ma, -1.0, 1.0, "can't tell", note))
            continue
        clusters = [ca[s].params.get("start") for s in slots]
        p = 1 - alpha / (2 * len(shared))
        d, lo, hi, _ = score_diff(x, y, True, None if None in clusters else clusters, p)
        verdict = "B better" if lo > 0 else "A better" if hi < 0 else "can't tell"
        note = None
        if n < NO_SPREAD_MIN and no_spread(lo, hi):  # every gap the same: few don't prove it
            verdict, note = "can't tell", (
                f"the scores have no spread, so {n} episodes can't settle it (at least "
                f"{NO_SPREAD_MIN} are needed)"
            )  # fmt: skip
        out.append(TaskScore(task, n, ma, mb, d, lo, hi, verdict, note))
    return out


def rank_axes(
    base: Rate, c: dict[tuple[str, float], list[store.Episode]]
) -> list[tuple[str, float | None, list[tuple[float, Rate]]]]:
    """Stress axes, most damaging first: earliest breaking point, then lowest mean success."""
    out = []
    for axis in sorted({ax for ax, _ in c if ax != "baseline"}):
        curve = sorted((sv, rate(v)) for (ax, sv), v in c.items() if ax == axis)
        out.append((axis, breaking_point(base, curve), curve))
    inf = float("inf")
    return sorted(
        out, key=lambda t: (inf if t[1] is None else t[1], sum(r.p for _, r in t[2]) / len(t[2]))
    )


# --------------------------------------------------------------------------- charts (inline SVG)
def _curve_svg(
    base: Rate, curve: list[tuple[float, Rate]], bp: float | None = None, w: int = 300, h: int = 150
) -> str:
    """Success vs severity. Accent only when the policy breaks, with a mark at the breaking point."""
    pts = [(0.0, base), *sorted(curve)]
    pad_l, pad_b, pad_t, pad_r = 32, 22, 8, 8
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b

    def x(s: float) -> float:
        return pad_l + s * iw

    def y(p: float) -> float:
        return pad_t + (1 - p) * ih

    band_top = " ".join(f"{x(s):.1f},{y(r.ci[1]):.1f}" for s, r in pts)
    band_bot = " ".join(f"{x(s):.1f},{y(r.ci[0]):.1f}" for s, r in reversed(pts))
    line = " ".join(f"{x(s):.1f},{y(r.p):.1f}" for s, r in pts)
    grid = "".join(
        f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>'
        f'<text x="{pad_l - 6}" y="{y(g) + 4:.1f}" class="tick" text-anchor="end">{int(g * 100)}</text>'
        for g in (0, 0.5, 1)
    )
    xt = "".join(
        f'<text x="{x(s):.1f}" y="{h - 6}" class="tick" text-anchor="middle">{s:g}</text>'
        for s in (0, 0.25, 0.5, 0.75, 1)
    )
    dots = "".join(f'<circle cx="{x(s):.1f}" cy="{y(r.p):.1f}" r="3" class="dot"/>' for s, r in pts)
    mark = (
        f'<line x1="{x(bp):.1f}" x2="{x(bp):.1f}" y1="{pad_t}" y2="{h - pad_b}" class="bp"/>'
        if bp is not None
        else ""
    )
    held = "" if bp is not None else " held"
    return (
        f'<svg viewBox="0 0 {w} {h}" class="curve{held}" role="img" aria-label="success vs severity">'
        f'{grid}{mark}<polygon points="{band_top} {band_bot}" class="band"/>'
        f'<polyline points="{line}" class="line"/>{dots}{xt}</svg>'
    )


def _bar(share: dict[str, int], total: int, colors: dict[str, str]) -> str:
    if not total:
        return ""
    segs = "".join(
        f'<span style="width:{n / total * 100:.2f}%;background:{colors[k]}" title="{html.escape(k)}: {n}"></span>'
        for k, n in share.items()
    )  # fmt: skip
    return f'<div class="stack">{segs}</div>'


def _clip(run_dir: Path, rel: str | None) -> str:
    if not rel:
        return ""
    p = run_dir / rel
    if not p.exists() or p.stat().st_size > MAX_CLIP_BYTES:
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<video src="data:video/mp4;base64,{b64}" muted loop playsinline controls preload="metadata"></video>'


def _verdict_detail(v, an: str, bn: str, seq=None, n_pairs: int = 0) -> str:
    """The verdict's numbers for a table cell, where both rates are already shown. `seq` is the
    sequential test replayed on the same pairs: it says how many episodes the answer needed."""
    lo, hi = v.diff_ci
    parts = []
    if v.diff:
        parts.append(f"{bn if v.diff > 0 else an} ahead by {abs(v.diff) * 100:.0f} pts")
    parts.append(f"{bn} − {an}: {signed_points(lo)} to {signed_points(hi)}")
    if v.more_trials:
        parts.append(f"~{v.more_trials} more episodes each to settle")
    if v.p_value is not None:
        p = v.p_value
        parts.append("paired exact p < 0.001" if p < 0.001 else f"paired exact p = {p:.3f}")
    if seq is not None and seq.stopped_at:
        parts.append(
            f"a sequential test would have decided after {seq.stopped_at} of {n_pairs} paired episodes"
        )
    return " · ".join(parts)


# --------------------------------------------------------------------------- page
CSS = """
.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.big{font-size:32px;line-height:1;font-weight:500;font-variant-numeric:tabular-nums;margin:8px 0}
.kv{display:flex;justify-content:space-between;gap:12px;font-size:14px;line-height:20px;
  border-top:1px solid var(--line);padding:6px 0}
.kv span:last-child{font-variant-numeric:tabular-nums;color:var(--fg2)}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:20px}
td,th{border-top:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{font-weight:500;color:var(--fg2)} td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.curve{width:100%;height:auto;margin-top:8px}.curve .grid{stroke:var(--line2);stroke-width:1}
.curve .tick{font:11px var(--mono);fill:var(--mut)}.curve .band{fill:var(--acc);opacity:.15}
.curve .line{fill:none;stroke:var(--acc);stroke-width:2}.curve .dot{fill:var(--acc)}
.curve .bp{stroke:var(--acc);stroke-width:1;stroke-dasharray:3 3}
.curve.held .band{fill:var(--ramp);opacity:.2}.curve.held .line{stroke:var(--ramp)}
.curve.held .dot{fill:var(--ramp)}
.tile .meta{margin-top:4px;min-height:32px}
.placemap{width:100%;max-width:360px;display:block;margin:8px 0 12px}
.placemap .frame{fill:none;stroke:var(--line2)}
.placemap .ok{fill:var(--new)}
.placemap .bad{fill:none;stroke:var(--gone);stroke-width:1.5}
.placemap .simonly{fill:none;stroke:var(--acc);stroke-width:2.5}
.placemap .armonly{fill:var(--acc)}
.placemap .axis{font:10px var(--mono);fill:var(--mut);text-anchor:middle}
.stack{display:flex;gap:1px;height:12px;border-radius:4px;overflow:hidden;background:var(--raised);margin:4px 0}
.stack span{display:block;height:100%}
.fails td:last-child{width:50%}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;line-height:20px;color:var(--fg2)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
video{width:100%;max-width:320px;border-radius:8px;display:block;margin-top:8px;background:#000}
.verdict{font-size:17px;line-height:24px;margin:4px 0}
.better{color:var(--new)}.worse{color:var(--gone)}.unsure{color:var(--warn)}
.pill{font:12px/16px var(--mono);color:var(--mut)}
.summary h2{margin:0 0 4px}
.summary ul{margin:0;padding:12px 0 12px 20px;border-top:1px solid var(--line)}
.summary ul:first-of-type{border-top:0}.summary li{margin:4px 0;color:var(--fg2)}
.tag i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:8px}
.summary b{color:var(--fg);font-weight:500}
"""


def summary_groups(
    runs: dict[Path, list[store.Episode]],
    published: dict[str, float],
    cells_of: dict[Path, dict] | None = None,
    metric: str = "success",
) -> list[list[str]]:
    """Findings for the top of the report, one group per run plus head-to-heads, from the rows.
    With metric "score" each run opens with its mean score and head-to-heads compare scores."""
    groups: list[list[str]] = []
    cells_of = cells_of or {f: cells(eps) for f, eps in runs.items()}
    said: set[str] = set()  # why failures carry no label: said once, not once per run
    for files in by_task(runs).values():
        for f in files:
            out: list[str] = []
            groups.append(out)
            eps = runs[f]
            name = eps[0].run
            c = cells_of[f]
            base = rate(c.get(("baseline", 0.0), []))
            lo, hi = base.ci
            line = (
                f"<b>{html.escape(name)}</b> succeeds {base.p * 100:.0f}% of the time "
                f"({lo * 100:.0f}–{hi * 100:.0f}%, n={base.n})"
            )
            pub = published.get(name)
            if pub is not None:
                where = "inside" if lo <= pub <= hi else "outside"
                line += f"; its model card says {pub * 100:.0f}%, {where} this interval"
            out.append(line + ".")
            if metric == "score" and (s := mean_score(c.get(("baseline", 0.0), []))).n:
                ci = (
                    f"{s.ci[0]:.2f}–{s.ci[1]:.2f}, n={s.n}"
                    if s.ci
                    else f"n={s.n}, too few for an interval"
                )
                out.insert(-1, f"<b>{html.escape(name)}</b>'s mean score is {s.mean:.2f} ({ci}).")
            ranked = rank_axes(base, c)
            broken = [(ax, bp, curve) for ax, bp, curve in ranked if bp is not None]
            if broken:
                axis, bp, curve = broken[0]
                top = max(curve)[1]
                what = axis_description(axis) or axis
                out.append(
                    f"Biggest weakness: <b>{html.escape(axis_label(axis))}</b> "
                    f"({html.escape(what)} at full severity): a clear drop from severity {bp:g}, "
                    f"down to {top.p * 100:.0f}% ({top.ci[0] * 100:.0f}–{top.ci[1] * 100:.0f}%) "
                    "at full severity."
                )
                if len(broken) > 1:
                    rest = ", ".join(
                        f"{html.escape(axis_label(ax))} (from {b:g})" for ax, b, _ in broken[1:]
                    )
                    out.append(f"Also breaks under: {rest}.")
            held = [ax for ax, bp, _ in ranked if bp is None]
            if held:
                n_min = min(r.n for ax, _, curve in ranked if ax in held for _, r in curve)
                out.append(
                    "Holds up under: "
                    + ", ".join(html.escape(axis_label(ax)) for ax in held)
                    + f" (no clear drop at {n_min} episodes per cell)."
                )
            fails = [e for e in c.get(("baseline", 0.0), []) if not e.success]
            if fails and (why := _unlabelled_why(fails)):
                if why not in said:
                    said.add(why)
                    out.append(f"Failures not labelled: {why}.")
            elif fails:
                lab, n = Counter(e.label_text for e in fails).most_common(1)[0]
                out.append(
                    f"Most common failure: <b>{html.escape(lab)}</b> ({n} of {len(fails)} baseline failures)."
                )
        out = []
        for other in files[1:]:
            a, b = runs[files[0]], runs[other]
            key = ("baseline", 0.0)
            ca, cb = cells_of[files[0]].get(key, []), cells_of[other].get(key, [])
            if metric == "score" and ca and cb:
                v = score_verdict(ca, cb, (a[0].run, b[0].run))[0]
                out.append(f"Head to head at baseline, on mean score: {html.escape(v.sentence)}")
                continue
            oa, ob, paired = pair(ca, cb)
            if oa and ob:
                v = compare(oa, ob, paired=paired, names=(a[0].run, b[0].run))
                out.append(f"Head to head at baseline: {html.escape(v.sentence)}")
        if out:
            groups.append(out)
    return groups


def summary(
    runs: dict[Path, list[store.Episode]],
    published: dict[str, float],
    cells_of: dict[Path, dict] | None = None,
    metric: str = "success",
) -> list[str]:
    """Plain-sentence findings for the top of the report, all derived from the rows."""
    return [line for g in summary_groups(runs, published, cells_of, metric) for line in g]


def load_runs(
    run_files: list[Path],
    combine: bool = False,
    notes: list[str] | None = None,
    names: dict[Path, str] | None = None,
) -> tuple[dict[Path, list[store.Episode]], dict[Path, list[Path]]]:
    """Rows per run, keyed by the run's first file, and the folders its rows came from (for
    reviews). Without `combine` every file is a run. With it, files holding the same run and task
    (one `relia pick` folder per stress cell) become one run; a clip keeps pointing at the folder
    it was saved in, and a row whose cell and slot another file already holds is refused, since it
    would count twice. Evaluation outputs (lerobot-eval, inspect-robots, vla-evaluation-harness,
    CSV) are read as `relia import` reads them, named by `names` (default: their own file names);
    their notes go to `notes`."""
    runs: dict[Path, list[store.Episode]] = {}
    dirs: dict[Path, list[Path]] = {}
    owner: dict[tuple[str, str], Path] = {}
    from relia.core.importer import load_rows, run_names

    files = list(dict.fromkeys(run_files))  # a file named twice is read once
    for f, name in zip(files, run_names(files), strict=True):
        eps, said = load_rows(
            f, (names or {}).get(f, name)
        )  # relia rows, or an evaluation output read directly
        if notes is not None:
            notes += said
        if not eps:
            continue
        here = f if f.is_dir() else f.parent
        eps = [replace(e, clip=str(here / e.clip)) if e.clip else e for e in eps]
        key = owner.setdefault((eps[0].run, eps[0].task), f) if combine else f
        if key not in runs:
            runs[key], dirs[key] = eps, [here]
            continue
        seen = {(e.cell, e.slot) for e in runs[key]}
        dup = next((e for e in eps if (e.cell, e.slot) in seen), None)
        if dup:
            raise ValueError(
                f"{f} and {key} both hold {dup.run} under {axis_label(dup.axis)} {dup.severity:g}, "
                f"seed {dup.seed}; combining them would count those episodes twice"
            )
        runs[key] += eps
        dirs[key].append(here)
    return runs, dirs


def summary_text(
    run_files: list[Path],
    published: dict[str, float] | None = None,
    combine: bool = False,
    metric: str = "success",
) -> str:
    """The report's summary as plain text, for a terminal or a chat message."""
    import re

    runs, _ = load_runs(run_files, combine)
    lines = summary(runs, published or {}, metric=metric)
    body = ["- " + html.unescape(re.sub(r"<[^>]+>", "", x)) for x in lines]
    return "\n".join([*notices(runs.values()), *body])


def markdown_card(
    run_files: list[Path],
    published: dict[str, float] | None = None,
    combine: bool = False,
    metric: str = "success",
) -> str:
    """A compact reliability card in Markdown, for a model card, a PR or a chat: per run the
    baseline rate with its interval (with metric "score": the mean score), where stress breaks
    it and its most common failure, then the report's summary (head-to-head verdicts included)
    and what was not checked."""
    import re

    published = published or {}
    runs, _ = load_runs(run_files, combine)
    if not runs:
        raise ValueError("no episodes in the given runs")
    out = ["## Reliability card", ""]
    for note in notices(runs.values()):
        out += [f"> {note}", ""]
    for note in score_notes(runs) if metric == "score" else []:
        out += [f"> {note}", ""]
    head = "Mean score (baseline)" if metric == "score" else "Success (baseline)"
    out += [
        f"| Policy | Task | {head} | 95% interval | Model card | Breaks first under "
        "| Most common failure |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(x) -> str:
        return str(x).replace("|", "\\|")

    for eps in runs.values():
        c = cells(eps)
        base = rate(c.get(("baseline", 0.0), []))
        broken = [(ax, bp) for ax, bp, _ in rank_axes(base, c) if bp is not None]
        stressed = any(ax != "baseline" for ax, _ in c)
        if not base.n:
            breaks = "needs baseline rows to judge" if stressed else "not stress-tested"
        elif broken:
            breaks = f"{axis_label(broken[0][0])}, from severity {broken[0][1]:g}"
        else:
            breaks = "no clear drop up to severity 1" if stressed else "not stress-tested"
        fails = Counter(e.label_text for e in c.get(("baseline", 0.0), []) if not e.success)
        common = (
            f"{fails.most_common(1)[0][0]} ({fails.most_common(1)[0][1]} of {sum(fails.values())})"
            if fails
            else "none"
        )
        pub = published.get(eps[0].run)
        claim = "" if pub is None else f"{pub * 100:.0f}%"
        if claim and base.n:  # inside or outside our interval, when there is one
            claim += " (inside)" if base.ci[0] <= pub <= base.ci[1] else " (outside)"
        rate_cell, ci_cell = (
            (
                f"{base.k}/{base.n} ({base.p * 100:.0f}%)",
                f"{base.ci[0] * 100:.0f}–{base.ci[1] * 100:.0f}%",
            )
            if base.n
            else ("no baseline rows", "—")
        )
        if metric == "score" and base.n:
            s = mean_score(c.get(("baseline", 0.0), []))
            rate_cell = f"{s.mean:.2f} (n={s.n})"
            ci_cell = f"{s.ci[0]:.2f}–{s.ci[1]:.2f}" if s.ci else "—"
        cols = [eps[0].run, eps[0].task, rate_cell, ci_cell, claim or "—", breaks, common]
        out.append("| " + " | ".join(cell(x) for x in cols) + " |")
    measured = []
    for eps in runs.values():
        if line := envelope_line(eps):
            measured.append(f"- {eps[0].run}: {line}")
    for names, cam, moved, warns in view_lines(runs):
        measured += [f"- Camera view ({names}), {cam}: {moved}"]
        measured += [
            f"- Camera view ({names}), {cam}: warning passed with --force: {w}" for w in warns
        ]
    if measured:
        out += ["", "**Measured during the run**", "", *measured]
    lines = summary(runs, published, metric=metric)
    if lines:
        out += ["", "**Summary**", ""]
        out += ["- " + html.unescape(re.sub(r"<[^>]+>", "", x)) for x in lines]
    labels = (
        ""
        if all(_unlabelled_why(eps) for eps in runs.values())
        else "failure labels are rule-based unless reviewed with `relia review`; "
    )
    seeds = f"; {TRAINING_SEED_NOTE}" if _compares_policies(runs) else ""
    if metric == "score":
        seeds += "; where stress breaks a run is judged on success rate, not score"
    out += [
        "",
        f"Not checked: {labels}rates are for these episodes' setup and seeds only{seeds}. "
        "Rebuild this card from the rows with `relia report ... --markdown`.",
    ]
    return "\n".join(out) + "\n"


def envelope_rate(eps: list[store.Episode]) -> tuple[Rate, str, float] | None:
    """race-real --demos: episodes that sent a command past the training demos' range, with the
    joint that went furthest. None when the range wasn't checked (no `envelope_demos` in the
    setup and no excursion recorded), so a clean checked run reads 0/n, not nothing."""
    import math

    left = [e for e in eps if e.params.get("envelope")]
    marked = [e for e in eps if e.setup.get("envelope_demos")]
    if not left and not marked:
        return None
    # rows from before #153 carry no marker; once any row does, a row without one (a session
    # run without --demos) wasn't checked and stays out of the count
    checked = (
        [e for e in eps if e.setup.get("envelope_demos") or e.params.get("envelope")]
        if marked
        else eps
    )
    worst, far = "", -math.inf
    for e in left:
        for joint, v in e.params["envelope"].items():
            if v["past"] > far:
                worst, far = joint, v["past"]
    return Rate(len(left), len(checked)), worst, far


def _furthest(worst: str, far: float) -> str:
    import math

    return (
        f"{worst} {far:g} past it (demos' units)"
        if math.isfinite(far)
        else (f"{worst} a non-finite command")
    )


def envelope_line(eps: list[store.Episode]) -> str:
    """One plain sentence for a card; empty when the range wasn't checked."""
    found = envelope_rate(eps)
    if found is None:
        return ""
    r, worst, far = found
    lo, hi = r.ci
    line = (
        f"{r.k}/{r.n} ({r.p * 100:.0f}%, {lo * 100:.0f}–{hi * 100:.0f}%) episodes sent a command "
        "past the training demos' range"
    )
    if worst:
        line += "; furthest: " + _furthest(worst, far)
    return line


def view_lines(runs: dict) -> list[tuple[str, str, str, list[str]]]:
    """race-real's camera check: per camera, what moved against training and any warning the
    operator passed with --force, once per distinct view with the runs that share it (both
    sides of a race share their session's). Every session's check is shown, oldest first."""
    import json

    shared: dict[str, list[str]] = {}
    found: dict[str, dict] = {}
    for eps in runs.values():
        for e in eps:
            if view := e.setup.get("view"):
                key = json.dumps(view, sort_keys=True)
                names = shared.setdefault(key, [])
                if e.run not in names:
                    names.append(e.run)
                found[key] = view
    out = []
    for key, names in shared.items():
        for cam, v in found[key].items():
            moved = (
                f"moved {v['dx']:+.1%} of the width, {v['dy']:+.1%} of the height; tilted "
                f"{v['degrees']:+.1f}°; {v['scale']:.0%} of the training size; brightness "
                f"{v['light']:.0%} of training"
            )
            out.append((", ".join(names), cam, moved, list(v.get("warnings") or [])))
    return out


def _stage_order(task: str, present: list[str]) -> list[str]:
    """Labels present, ordered by how far the episode got; labels outside the rules go last."""
    known = [lab for lab in task_labels(task) if lab in present]
    return known + [lab for lab in present if lab not in known]


def _label_colors(task: str, labels: list[str]) -> dict[str, str]:
    """One ramp from light grey (got nowhere) to ink (nearly made it), same meaning in every run."""
    known = [lab for lab in task_labels(task) if lab in labels]
    out = {lab: "var(--line2)" for lab in labels}  # outside the rules
    for i, lab in enumerate(known):
        pct = 100 * i / (len(known) - 1) if len(known) > 1 else 100
        out[lab] = f"color-mix(in oklab, var(--acc) {pct:.0f}%, var(--ramp))"
    return out


def _fitted(review: dict, now: str) -> bool:
    """A correction the rules were later changed to match (it helped fit the change)."""
    return (
        review["verdict"] != "confirm"
        and now != review["rule_label"]
        and now == review.get("label")
    )


IMPORTED_WHY = "imported from lerobot-eval, which records no reward trace"


def _imported(eps) -> bool:
    return bool(eps) and all((e.setup or {}).get("source") == "lerobot-eval" for e in eps)


RACE_REAL_WHY = "a race-real session records only whether each episode succeeded"


def _unlabelled_why(eps) -> str | None:
    """Why these rows carry no failure labels, or None when they can have them."""
    if _imported(eps):
        return IMPORTED_WHY
    if eps and all("placement" in e.params and e.label is None for e in eps):
        return RACE_REAL_WHY
    return None


def _imported_note(runs: dict) -> str:
    rows = [e for eps in runs.values() for e in eps]
    out = ""
    n = sum(1 for e in rows if (e.setup or {}).get("source") == "lerobot-eval")
    if n:
        out += (
            f"<li>{n:,} rows were imported from lerobot-eval: no reward traces or clips, so their "
            "failures are not labelled, and <code>relia verify</code> can't rerun them.</li>"
        )
    n = sum(1 for e in rows if (e.setup or {}).get("source") == "inspect-robots")
    if n:
        out += (
            f"<li>{n:,} rows were imported from inspect-robots logs: failure labels are the "
            "termination reasons the runs stated, trials pair by scene and epoch, and "
            "<code>relia verify</code> can't rerun them.</li>"
        )
    return out


# A paired gap between two runs bounds rollout noise for those weights. Changing only the
# training seed moved one so101-sim checkpoint by 17 points (finding 17), as much as a data change.
TRAINING_SEED_NOTE = "one trained checkpoint per run, so training-seed variation is not checked"


def _compares_policies(runs: dict) -> bool:
    """Two or more policies (by run name), not one policy split across files."""
    return len({eps[0].run for eps in runs.values() if eps}) > 1


def _training_seed_note(runs: dict) -> str:
    if not _compares_policies(runs):
        return ""
    return (
        f"<li>Gaps between runs use {TRAINING_SEED_NOTE}: retraining with another seed can move "
        "a rate as much as a data or recipe change, so a gap says which weights are better, not "
        "which recipe.</li>"
    )


def _unrecorded_setup_note(runs: dict) -> str:
    rows = [e for eps in runs.values() for e in eps]
    old = sum(1 for e in rows if not e.setup)
    if not old:
        return ""
    return (
        f"<li>{old:,} of {len(rows):,} rows predate setup records (code, versions, device), so a "
        "setup change between those runs would not be flagged; <code>relia verify</code> checks "
        "that they still reproduce.</li>"
    )


def placement_regions(eps: list[store.Episode]) -> list[tuple[str, Rate]]:
    """Success by quarter of the table, from rows that record a placement (real-robot or
    relia-sim sessions): near/far (y) by left/right (x), split at the middle of what was used."""
    placed = [e for e in eps if isinstance(e.params.get("placement"), dict)]
    if not placed:
        return []
    xs = [e.params["placement"]["x_mm"] for e in placed]
    ys = [e.params["placement"]["y_mm"] for e in placed]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    out = []
    for near in (True, False):
        for left in (True, False):
            sel = [
                e for e in placed
                if (e.params["placement"]["y_mm"] < my) == near
                and (e.params["placement"]["x_mm"] < mx) == left
            ]  # fmt: skip
            name = f"{'near' if near else 'far'} {'left' if left else 'right'}"
            out.append((name, rate(sel)))
    return out


def _placement_svg(eps: list[store.Episode], kind=None) -> str:
    """Every episode as a dot where the object started: filled = success, ring = failure, or
    the class `kind(e)` gives it."""
    placed = [e for e in eps if isinstance(e.params.get("placement"), dict)]
    xs = [e.params["placement"]["x_mm"] for e in placed]
    ys = [e.params["placement"]["y_mm"] for e in placed]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h, pad = 300.0, 220.0, 14.0
    sx = (w - 2 * pad) / max(x1 - x0, 1)
    sy = (h - 2 * pad) / max(y1 - y0, 1)
    dots = []
    for e in placed:
        px = pad + (e.params["placement"]["x_mm"] - x0) * sx
        py = h - pad - (e.params["placement"]["y_mm"] - y0) * sy  # far from the robot is up
        cls = kind(e) if kind else ("ok" if e.success else "bad")
        dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" class="{cls}"/>')
    return (
        f'<svg viewBox="0 0 {w:g} {h:g}" class="placemap" role="img" aria-label="success by '
        f'placement"><rect x="1" y="1" width="{w - 2:g}" height="{h - 2:g}" class="frame"/>'
        f'{"".join(dots)}<text x="{w / 2:g}" y="{h - 2:g}" class="axis">robot side</text></svg>'
    )


def sim_vs_arm(runs: dict) -> list[tuple[str, str, dict[str, list[store.Episode]]]]:
    """(sim run, arm run, placements grouped by outcome) for every simulated run and real-robot
    run that share placements: the sim-to-real gap, placement by placement."""
    sims = [eps for eps in runs.values() if eps and all(e.env == "sim" for e in eps)]
    arms = [
        eps
        for eps in runs.values()
        if eps and all(e.env == "real" for e in eps) and not is_synthetic(eps)
    ]
    out = []
    for s in sims:
        for a in arms:
            by = {e.slot: e for e in a if e.params.get("placement")}
            shared = [(e, by[e.slot]) for e in s if e.slot in by]
            if not shared:
                continue
            groups: dict[str, list[store.Episode]] = {
                k: [] for k in ("both", "sim", "arm", "neither")
            }
            for se, ae in shared:
                key = {(True, True): "both", (True, False): "sim", (False, True): "arm"}.get(
                    (se.success, ae.success), "neither"
                )
                groups[key].append(se)
            out.append((s[0].run, a[0].run, groups))
    return out


def _sim_vs_arm_section(runs: dict) -> list[str]:
    out = []
    for sim, arm, g in sim_vs_arm(runs):
        n = sum(len(v) for v in g.values())
        kind = {e.slot: k for k, v in g.items() for e in v}
        cls = {"both": "ok", "sim": "simonly", "arm": "armonly", "neither": "bad"}
        eps = [e for v in g.values() for e in v]
        s_ok, a_ok = len(g["both"]) + len(g["sim"]), len(g["both"]) + len(g["arm"])
        out.append(
            f"<h2>{html.escape(sim)} in sim vs {html.escape(arm)} on the arm</h2>"
            f'<p class="note">The same {n} placements. Filled = succeeded in both, ring = failed '
            "in both, accent ring = only in sim, accent dot = only on the arm.</p>"
            f'<section class="card tile">{_placement_svg(eps, lambda e, k=kind, c=cls: c[k[e.slot]])}'
            f'<div class="kv"><span>Sim</span><span>{s_ok}/{n}</span></div>'
            f'<div class="kv"><span>Arm</span><span>{a_ok}/{n}</span></div>'
            f'<div class="kv"><span>Both</span><span>{len(g["both"])}</span></div>'
            f'<div class="kv"><span>Only in sim</span><span>{len(g["sim"])}</span></div>'
            f'<div class="kv"><span>Only on the arm</span><span>{len(g["arm"])}</span></div>'
            f'<div class="kv"><span>Neither</span><span>{len(g["neither"])}</span></div>'
            "</section>"
        )
    return out


def _not_shown(runs: dict) -> str:
    """The report's "What this report does not show" items, as <li> elements."""
    return (
        "<li>Simulation only: real cameras, lighting and hardware differ.</li>"
        "<li>Stress axes are synthetic and one at a time; real failures combine them.</li>"
        "<li>Stress cells use fewer episodes than the baseline, so their intervals are wider.</li>"
        "<li>Failure labels follow the stages the simulator reports, plus relia's own check for "
        "contact by any robot part where a row recorded it; they say where an episode stopped, "
        f"not why.</li>{_training_seed_note(runs)}{_unrecorded_setup_note(runs)}"
        f"{_imported_note(runs)}"
    )


def write_report(
    run_files: list[Path],
    out: Path,
    title: str = "Reliability report",
    published: dict[str, float] | None = None,
    combine: bool = False,
    metric: str = "success",
) -> Path:
    runs, dirs = load_runs(run_files, combine)
    if not runs:
        raise ValueError("no episodes in the given runs")
    published = published or {}
    body = [f"<h1>{html.escape(title)}</h1>"]
    synthetic = any(is_synthetic(eps) for eps in runs.values())
    for note in notices(runs.values()):
        body.append(f'<p class="note"><b>{_html_code(note)}</b></p>')
    total = sum(len(e) for e in runs.values())
    n_real = sum(e.env == "real" for eps in runs.values() for e in eps)
    kind = "real-robot" if n_real == total else ("simulated" if n_real == 0 else "")
    kind = "synthetic" if synthetic else kind
    sub = f"{total:,} {kind + ' ' if kind else ''}episodes. "
    sub += "Every rate shows its 95% interval and sample size."
    if metric == "score":
        sub += (
            " The summary and the mean scores compare partial credit in [0, 1] (a row with no "
            "score counts 1 for a success, 0 for a failure); the curves and tables below show "
            "success rates."
        )
    if len(runs) > 1 and any(e.params.get("seed_assumed") for v in runs.values() for e in v):
        sub += (
            " A run recorded no seeds, so comparisons pair episodes by episode order, assuming "
            "every run used the same lerobot-eval --seed."
        )
    elif len(runs) > 1:
        sub += " Policies on the same task share seeds, so their comparisons are paired."
    body.append(f'<p class="sub">{sub}</p>')

    cells_of = {f: cells(eps) for f, eps in runs.items()}
    groups = summary_groups(runs, published, cells_of, metric)
    if groups:
        blocks = "".join("<ul>" + "".join(f"<li>{x}</li>" for x in g) + "</ul>" for g in groups)
        body.append(f'<section class="card summary"><h2>Summary</h2>{blocks}</section>')

    for task, files in by_task(runs).items():
        body.append(f"<h2>{html.escape(task)}</h2>")
        # ---- headline cards
        cards = []
        for f in files:
            eps = runs[f]
            c = cells_of[f]
            base = rate(c.get(("baseline", 0.0), []))
            pub = published.get(eps[0].run)
            pub_line = ""
            if pub is not None:
                inside = base.ci[0] <= pub <= base.ci[1]
                pub_line = (
                    f'<div class="kv"><span>Model card says</span><span>{pub * 100:.0f}% · '
                    f"{'inside' if inside else 'outside'} our interval</span></div>"
                )
            measured = ""
            if env := envelope_rate(eps):
                measured += (
                    f'<div class="kv"><span>Left the demos\' range</span><span>{env[0].k}/'
                    f"{env[0].n} · {env[0].text().rsplit(' · n=', 1)[0]}</span></div>"
                )
                if env[1]:
                    measured += f'<p class="meta">Furthest: {html.escape(_furthest(*env[1:]))}</p>'
            if metric == "score":
                measured += (
                    '<div class="kv"><span>Mean score (baseline)</span>'
                    f"<span>{mean_score(c.get(('baseline', 0.0), [])).text()}</span></div>"
                )
            if base.n:
                margin_s = f"{trials_for_margin(base.p, 0.02):,}"
                # above 95% there is no +5 points to detect; min(0.99, p + 0.05) made it a drop
                plus5 = trials_needed(base.p, base.p + 0.05) if base.p <= 0.95 + 1e-9 else None
                plus5_s = f"{plus5:,}" if plus5 is not None else "—"
            else:
                margin_s = plus5_s = "no baseline rows"
            cards.append(
                f'<section class="card"><div class="card-head"><h3>{html.escape(eps[0].run)}</h3>'
                + (
                    f'<span class="meta">{html.escape(Path(eps[0].policy).name)}</span>'
                    if Path(eps[0].policy).name != eps[0].run
                    else ""
                )
                + "</div>"
                f'<div class="big">{base.p * 100:.0f}%</div>'
                f'<p class="pill">{base.text()} · baseline</p>{pub_line}'
                f'<div class="kv"><span>Episodes for ±2 points</span><span>{margin_s}</span></div>'
                f'<div class="kv"><span>Episodes per policy to detect +5 points</span>'
                f"<span>{plus5_s}</span></div>{measured}</section>"
            )
        body.append(f'<div class="grid2">{"".join(cards)}</div>')
        views = view_lines({f: runs[f] for f in files})
        if views:
            kv = "".join(
                f'<div class="kv"><span>{html.escape(cam)} ({html.escape(names)})</span>'
                f"<span>{html.escape(moved)}</span></div>"
                + "".join(
                    f'<p class="note">Warning passed with --force: {html.escape(w)}</p>'
                    for w in warns
                )
                for names, cam, moved, warns in views
            )
            body.append(
                '<section class="card"><h3>Camera view against training</h3>'
                f'{kv}<p class="meta">Measured before each session\'s first episode.</p></section>'
            )

        # ---- where on the table it fails (rows with placements)
        maps = []
        for f in files:
            eps = runs[f]
            regions = placement_regions(eps)
            if not regions:
                continue
            kv = "".join(
                f'<div class="kv"><span>{html.escape(n)}</span><span>{r.text()}</span></div>'
                for n, r in regions
            )
            maps.append(
                f'<section class="card tile"><h3>{html.escape(eps[0].run)}</h3>'
                f"{_placement_svg(eps)}{kv}</section>"
            )
        if maps:
            body.append("<h2>Where on the table it fails</h2>")
            body.append(
                '<p class="note">Each dot is one episode, where the object started: filled = '
                "success, ring = failure. Quarters split the used area at its middle; with few "
                "episodes per quarter the intervals are wide, so read them before the dots.</p>"
            )
            body.append(f'<div class="grid2">{"".join(maps)}</div>')
        body += _sim_vs_arm_section(runs)

        # ---- stress curves (first run with stress cells)
        for f in files:
            eps = runs[f]
            c = cells_of[f]
            base = rate(c.get(("baseline", 0.0), []))
            ranked = rank_axes(base, c)
            if not ranked:
                continue
            body.append(f"<h2>What breaks {html.escape(eps[0].run)}</h2>")
            body.append(
                '<p class="note">Success rate (%) as each stress grows from 0 (baseline) to 1. '
                "Shaded: 95% interval. Breaking point: the first severity whose whole interval "
                "is below the baseline's.</p>"
            )
            tiles = []
            for a, bp, curve in ranked:
                at1 = dict(curve).get(1.0)
                tiles.append(
                    f'<section class="card tile"><h3>{html.escape(axis_label(a))}</h3>'
                    f'<p class="meta">{html.escape(axis_description(a))}</p>'
                    f"{_curve_svg(base, curve, bp)}"
                    f'<div class="kv"><span>Breaking point</span><span>{"none up to 1" if bp is None else f"severity {bp:g}"}</span></div>'
                    + (f'<div class="kv"><span>At severity 1</span><span>{at1.text()}</span></div>' if at1 else "")
                    + "</section>"
                )  # fmt: skip
            body.append(f'<div class="grid2">{"".join(tiles)}</div>')

        # ---- failure taxonomy
        for f in files:
            eps = runs[f]
            fails = [e for e in eps if not e.success]
            if not fails:
                continue
            label_counts = Counter(e.label_text for e in fails).most_common()
            labels = _stage_order(rule_task(eps[0]), [lab for lab, _ in label_counts])
            colors = _label_colors(rule_task(eps[0]), labels)
            c = cells_of[f]
            rows = []
            order = sorted(c, key=lambda k: (k[0] != "baseline", k[0], k[1]))
            for key in order:
                v = c[key]
                fv = Counter(e.label_text for e in v if not e.success)
                share = {lab: fv[lab] for lab in labels if fv[lab]}
                name = cell_name(*key)
                rows.append(
                    f'<tr><td>{html.escape(name)}</td><td class="n">{sum(fv.values())}/{len(v)}</td>'
                    f"<td>{_bar(share, len(v), colors)}</td></tr>"
                )
            run_dir = Path()  # load_runs made every clip path point at its own folder
            examples = []
            for lab, n_lab in label_counts:
                with_clip = [e for e in fails if e.label_text == lab and e.clip]
                # Prefer an unstressed example: it shows the policy's own failure mode.
                ex = min(with_clip, key=lambda e: (e.axis != "baseline", e.severity), default=None)
                examples.append(
                    f'<section class="card"><p class="tag"><i style="background:{colors[lab]}"></i>'
                    f"{n_lab} failures</p><h3>{html.escape(lab)}</h3>"
                    + (
                        f'<p class="pill">example: {html.escape(ex.axis)} {ex.severity:g}, seed {ex.seed}</p>'
                        + _clip(run_dir, ex.clip)
                        if ex
                        else ""
                    )
                    + "</section>"
                )  # fmt: skip
            legend = "".join(
                f'<span><i style="background:{colors[lab]}"></i>{html.escape(lab)}</span>'
                for lab in labels
            )
            body.append(f"<h2>How {html.escape(eps[0].run)} fails</h2>")
            with_contact = sum(e.contact_hold is not None for e in eps)
            src = label_source(rule_task(eps[0]), bool(with_contact))
            partial = (
                f" The contact check was recorded for {with_contact:,} of {len(eps):,} episodes; "
                "the rest use the simulator's checks only."
                if 0 < with_contact < len(eps)
                else ""
            )
            if why := _unlabelled_why(eps):
                src, partial = None, f"Not labelled: {why}. "
            body.append(
                '<p class="note">'
                + (f"Labels come from {html.escape(src)}.{partial} " if src else partial)
                + "Bars: share of episodes in each condition that failed, by how.</p>"
            )
            from relia.core.review import (  # review imports Rate
                _key,
                accuracy,
                latest,
                read_reviews,
            )

            reviews = latest([r for d in dirs[f] for r in read_reviews(d)])
            current = {_key(e): e.label_text for e in fails}

            # A correction the rules were later changed to match helped fit that change, so it can't
            # score it: leave it out. Every other review counts against today's labels.
            blind = [r for r in reviews if not _fitted(r, current.get(_key(r), r["rule_label"]))]
            moved = len(reviews) - len(blind)
            acc = accuracy(blind, current)
            if "all" in acc:
                a = acc["all"]
                lo, hi = a.ci
                per = [(r, lab) for lab, r in acc.items() if lab != "all" and r.n >= 3]
                worst = min(per, key=lambda x: x[0].p, default=None)
                weak = (
                    f" Weakest: {html.escape(worst[1])}, {worst[0].k} of {worst[0].n}."
                    if worst and worst[0].p < a.p
                    else ""
                )
                it = "them" if moved != 1 else "it"
                s = "s" if moved != 1 else ""
                left = (
                    f" {moved} review{s} left out: the rules changed because of {it}."
                    if moved
                    else ""
                )
                body.append(
                    f'<p class="note"><b>Checked by a person:</b> {a.k} of {a.n} sampled labels '
                    f"confirmed ({a.p * 100:.0f}%, {lo * 100:.0f}–{hi * 100:.0f}%).{weak}{left}</p>"
                )
            body.append(f'<div class="legend">{legend}</div>')
            body.append(f'<section class="card"><table class="fails"><tr><th>Condition</th><th>Failed</th><th>How</th></tr>{"".join(rows)}</table></section>')  # fmt: skip
            body.append(f'<div class="grid2">{"".join(examples)}</div>')

        # ---- comparisons
        if len(files) >= 2:
            a_f = files[0]
            body.append("<h2>Is the other policy better?</h2>")
            for b_f in files[1:]:
                items = []
                a, b = runs[a_f], runs[b_f]
                ca, cb = cells_of[a_f], cells_of[b_f]
                for axis, sev in shared_cells(ca, cb):
                    oa, ob, paired = pair(ca[(axis, sev)], cb[(axis, sev)])
                    clusters = starts(ca[(axis, sev)], cb[(axis, sev)]) if paired else None
                    v = compare(
                        oa, ob, paired=paired, names=(a[0].run, b[0].run), clusters=clusters
                    )
                    cls = {"B better": "better", "A better": "worse"}.get(v.decision, "unsure")
                    cond = cell_name(axis, sev)
                    seq, n_pairs = None, 0
                    if paired:
                        sa, sb, _ = seed_order_pairs(ca[(axis, sev)], cb[(axis, sev)])
                        seq, n_pairs = (
                            sequential_paired(sa, sb, names=(a[0].run, b[0].run)),
                            len(sa),
                        )
                    detail = _verdict_detail(v, a[0].run, b[0].run, seq, n_pairs)
                    if repeats(clusters):
                        detail += (
                            f" · {len(oa)} pairs replay {len(set(clusters))} starting states, "  # type: ignore[arg-type]
                            "counted as such"
                        )
                    items.append(
                        f'<tr><td>{html.escape(cond)}</td><td class="n">{rate(ca[(axis, sev)]).text()}</td>'
                        f'<td class="n">{rate(cb[(axis, sev)]).text()}</td>'
                        f'<td><p class="verdict {cls}">{html.escape(v.decision)}</p><p class="pill">{html.escape(detail)}</p></td></tr>'
                    )  # fmt: skip
                if not items:  # no cell in common: nothing to put under the headers
                    continue
                hdr = f"<tr><th>Condition</th><th>{html.escape(a[0].run)}</th><th>{html.escape(b[0].run)}</th><th>Verdict</th></tr>"
                body.append(f'<section class="card"><table>{hdr}{"".join(items)}</table></section>')
            notes = [  # real differences only; unrecorded setups go to the limits section
                f"{html.escape(runs[b_f][0].run)}: {html.escape('; '.join(d))}"
                for b_f in files[1:]
                if (
                    d := [
                        x
                        for x in setup_differences(runs[a_f], runs[b_f])
                        if "not recorded" not in x
                    ]
                )
            ]
            for b_f in files[1:]:
                rows = per_task_verdicts(runs[a_f], runs[b_f])
                if len(rows) < 2:
                    continue
                an, bn = runs[a_f][0].run, runs[b_f][0].run
                names = {"B better": f"{bn} better", "A better": f"{an} better"}
                trs = "".join(
                    f'<tr><td>{html.escape(r.task)}</td><td class="n">{r.a_ok}/{r.n}</td>'
                    f'<td class="n">{r.b_ok}/{r.n}</td>'
                    f'<td class="n">{signed_points(r.lo)} to {signed_points(r.hi)}</td>'
                    f"<td>{html.escape(names.get(r.verdict, r.verdict))}</td></tr>"
                    for r in rows
                )
                body.append(
                    f"<h3>By task: {html.escape(an)} vs {html.escape(bn)}</h3>"
                    f'<section class="card"><table><tr><th>Task</th><th>{html.escape(an)}</th>'
                    f"<th>{html.escape(bn)}</th><th>{html.escape(bn)} − {html.escape(an)}</th>"
                    f"<th>Verdict</th></tr>{trs}</table>"
                    f'<p class="note">Intervals hold for all {len(rows)} tasks at once '
                    "(Bonferroni), so a single task needs a clear gap to stand out.</p></section>"
                )  # fmt: skip
            if notes:
                body.append(
                    '<p class="note"><b>Setup differs</b> between compared runs, so a gap may come '
                    f"from the setup rather than the policy. {' · '.join(notes)}</p>"
                )

    body.append(
        f'<h2>What this report does not show</h2><ul class="note">{_not_shown(runs)}</ul>'
        '<p class="foot">Made with relia. Rebuild: <code>relia report runs/*/episodes.jsonl</code></p>'
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(title, "".join(body), width=1080, css=CSS))
    return out


# --------------------------------------------------------------------------- JSON bundle
SCHEMA_VERSION = 1


def _ci(r: Rate) -> list[float]:
    return list(r.ci)


def _rate_json(r: Rate) -> dict:
    return {"k": r.k, "n": r.n, "rate": r.p if r.n else None, "ci_95": _ci(r)}


def _sha256(path: Path) -> tuple[str | None, list[str]]:
    """Digest of an input and the files it covers: a file itself; a run folder its rows file; an
    IsaacLab-Arena folder its episode_results files; any other folder (a lerobot-eval output) its
    JSON files, in name order."""
    import hashlib

    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest(), [path.name]
    rows = path / "episodes.jsonl"
    if rows.is_file():
        return hashlib.sha256(rows.read_bytes()).hexdigest(), [rows.name]
    from relia.core.importer import arena_files

    arena = arena_files(path)  # IsaacLab-Arena keeps its results in job subfolders
    if arena:
        h = hashlib.sha256()
        names = [f.relative_to(path).as_posix() for f in arena]
        for name, f in zip(names, arena, strict=True):
            h.update(name.encode() + b"\0" + f.read_bytes() + b"\0")
        return h.hexdigest(), names
    found = sorted(p for p in path.glob("*.json*") if p.is_file())
    if not found:
        return None, []
    h = hashlib.sha256()
    for p in found:
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest(), [p.name for p in found]


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def report_data(
    run_files: list[Path],
    published: dict[str, float] | None = None,
    combine: bool = False,
    metric: str = "success",
) -> dict:
    """Everything the report shows, as data, rebuilt from the rows and reviews only (no clock,
    no paths beyond the inputs), so the same rows give the same JSON: for CI archives and audits.
    With metric "score" each run adds its baseline mean score and each compared cell a score
    verdict."""
    from relia import __version__
    from relia.core.importer import load_rows, run_names
    from relia.core.review import _key, accuracy, latest, read_reviews

    published = published or {}
    files = list(dict.fromkeys(run_files))
    inputs = []
    for f, name in zip(files, run_names(files), strict=True):
        eps, _ = load_rows(f, name)
        digest, covers = _sha256(f)
        inputs.append({"path": str(f), "run": eps[0].run if eps else None,
                       "episode_count": len(eps), "sha256": digest, "hashed": covers})  # fmt: skip
    runs, dirs = load_runs(files, combine)
    if not runs:
        raise ValueError("no episodes in the given runs")
    import hashlib

    from relia.core.review import REVIEWS

    review_files = []  # person verdicts change the bundle, so they are inputs too
    for d in dict.fromkeys(d for ds in dirs.values() for d in ds):
        rv = d / REVIEWS
        if rv.is_file():
            review_files.append(
                {"path": str(rv), "sha256": hashlib.sha256(rv.read_bytes()).hexdigest()}
            )
    cells_of = {f: cells(eps) for f, eps in runs.items()}
    out_runs = []
    for f, eps in runs.items():
        c = cells_of[f]
        base = rate(c.get(("baseline", 0.0), []))
        pub = published.get(eps[0].run)
        stress = {
            axis: {
                "breaking_point": bp,
                "curve": [{"severity": sev, **_rate_json(r)} for sev, r in curve],
            }
            for axis, bp, curve in rank_axes(base, c)
        }
        fails = [e for e in eps if not e.success]
        by_cell: dict[str, dict[str, int]] = {}
        for e in sorted(fails, key=lambda e: (e.axis != "baseline", e.cell)):
            name = cell_name(*e.cell)
            by_cell.setdefault(name, {})
            by_cell[name][e.label_text] = by_cell[name].get(e.label_text, 0) + 1
        with_contact = sum(e.contact_hold is not None for e in eps)
        why = _unlabelled_why(eps)
        failures = {
            "label_source": None if why else label_source(rule_task(eps[0]), bool(with_contact)),
            "not_labelled": why,
            **{k: dict(sorted(v.items())) for k, v in by_cell.items()},
        }
        reviews = latest([r for d in dirs[f] for r in read_reviews(d)])
        current = {_key(e): e.label_text for e in fails}
        blind = [r for r in reviews if not _fitted(r, current.get(_key(r), r["rule_label"]))]
        acc = accuracy(blind, current)
        rev = None
        if "all" in acc:
            a = acc["all"]
            rev = {"reviewed": a.n, "agreed": a.k, "accuracy": a.p, "ci_95": _ci(a),
                   "left_out_fitted": len(reviews) - len(blind),
                   "per_label": {lab: _rate_json(r) for lab, r in sorted(acc.items())
                                 if lab != "all"}}  # fmt: skip
        env = envelope_rate(eps)
        if metric == "score":
            sc = mean_score(c.get(("baseline", 0.0), []))
            score_json = {"baseline_score": {
                "n": sc.n, "mean": sc.mean, "ci_95": list(sc.ci) if sc.ci else None,
                "no_score": sc.no_score}}  # fmt: skip
        else:
            score_json = {}
        out_runs.append({
            "run": eps[0].run, "task": eps[0].task, "policy": eps[0].policy,
            "episodes": len(eps), "baseline": _rate_json(base),
            "published": None if pub is None else {
                "rate": pub, "inside_ci": bool(base.n) and base.ci[0] <= pub <= base.ci[1]},
            "stress": stress, "failures": failures, "reviews": rev,
            "envelope": None if env is None else {
                **_rate_json(env[0]), "furthest_joint": env[1] or None,
                "furthest_past": env[2] if env[1] and math.isfinite(env[2]) else None},
            **score_json,
        })  # fmt: skip
    comparisons = []
    for task_files in by_task(runs).values():
        a_f = task_files[0]
        for b_f in task_files[1:]:
            a, b = runs[a_f], runs[b_f]
            ca, cb = cells_of[a_f], cells_of[b_f]
            names = (a[0].run, b[0].run)
            out_cells, any_paired = [], False
            for axis, sev in shared_cells(ca, cb):
                oa, ob, paired = pair(ca[(axis, sev)], cb[(axis, sev)])
                any_paired |= paired
                clusters = starts(ca[(axis, sev)], cb[(axis, sev)]) if paired else None
                v = compare(oa, ob, paired=paired, names=names, clusters=clusters)
                seq = None
                if paired:
                    sa, sb, total = seed_order_pairs(ca[(axis, sev)], cb[(axis, sev)])
                    s = sequential_paired(sa, sb, names=names)
                    seq = {"pairs_used": len(sa), "pairs_total": total, "verdict": s.decision,
                           "stopped_at": s.stopped_at, "e_value": s.e_value}  # fmt: skip
                out_cells.append({
                    "axis": axis, "severity": sev, "paired": paired, "n_a": len(oa),
                    "n_b": len(ob), "k_a": sum(oa), "k_b": sum(ob), "diff": v.diff,
                    "diff_ci": list(v.diff_ci), "p_value": v.p_value,
                    "more_trials": v.more_trials, "verdict": v.decision,
                    "sentence": v.sentence, "sequential": seq,
                })  # fmt: skip
                if metric == "score":
                    sv, sp, sa_, sb_ = score_verdict(ca[(axis, sev)], cb[(axis, sev)], names)
                    out_cells[-1]["score"] = {
                        "paired": sp, "n_a": len(sa_), "n_b": len(sb_),
                        "mean_a": sum(sa_) / len(sa_), "mean_b": sum(sb_) / len(sb_),
                        "diff": sv.diff, "diff_ci": list(sv.diff_ci), "verdict": sv.decision,
                        "episodes_needed": sv.more_trials, "sentence": sv.sentence,
                    }  # fmt: skip
            comparisons.append({"run_a": names[0], "run_b": names[1], "task": a[0].task,
                                "paired": any_paired, "cells": out_cells,
                                "setup_differs": setup_differences(a, b)})  # fmt: skip
    items = re.findall(r"<li>(.*?)</li>", _not_shown(runs), flags=re.S)
    return {
        "schema_version": SCHEMA_VERSION,
        "relia_version": __version__,
        "metric": metric,
        "inputs": inputs,
        "reviews_files": review_files,
        "synthetic": any(is_synthetic(eps) for eps in runs.values()),
        "notices": notices(runs.values()),
        "completeness": [completeness(eps) for eps in runs.values()],
        "runs": out_runs,
        "comparisons": comparisons,
        "not_checked": [_text(x) for x in items],
    }

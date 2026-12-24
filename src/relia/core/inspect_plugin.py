"""relia as an inspect-robots analyzer: `inspect-robots analyze relia LOG.json ...`.

inspect-robots finds it through the `inspect_robots.analyzers` entry point, so installing
relia-robotics next to inspect-robots is all it takes; relia does not depend on inspect-robots.
Read-only. Each log is first re-scored from its annotations (operator re-judgements change which
trials count), so relia judges what inspect-robots shows, then turned into rows the way
`relia import` does: pairing by scene and epoch, success when the scorer reaches 1.

- every log: its success rate with a 95% interval, and a Markdown reliability card in `files`
  (inspect-robots writes it under `--out`, else in the current folder);
- two logs of the same task: the head-to-head (paired Newcombe interval, exact McNemar), the
  trials still needed when it can't tell yet, and the anytime-valid sequential check;
- three or more: rank ranges from `relia rank`'s bootstrap.

When any trial scored strictly between 0 and 1 (a partial-credit rubric), each run also gets
its mean score with a 95% Student-t interval, two logs a mean-score head-to-head (paired as
above, as `relia compare --metric score`), and three or more a rank on mean score: runs that
tie on full successes can still differ in how far they got. Binary logs read as before.

Standard library plus relia core; inspect-robots is imported only when it handed over the logs.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from relia.core import store
from relia.core.importer import inspect_robots_rows
from relia.core.rank import from_episodes, rank
from relia.core.report import (
    markdown_card,
    mean_score,
    pair,
    rate,
    score_verdict,
    seed_order_pairs,
    summary_text,
)
from relia.core.stats import compare, sequential_paired

CARD = "reliability-card.md"
BASELINE = ("baseline", 0.0)


@dataclass(frozen=True)
class _Analysis:  # inspect_robots.analyzer.Analysis, for callers without inspect-robots
    name: str
    text: str
    data: Mapping[str, Any] = field(default_factory=dict)
    files: Mapping[str, str] = field(default_factory=dict)


def _log_dict(item: Any) -> dict:
    """The log as relia reads it: re-scored from its annotations when it is an EvalLog."""
    if isinstance(item.log, Mapping):  # already JSON (a caller that read the file itself)
        return dict(item.log)
    from inspect_robots.analyzer import rescore

    return rescore(item.log, item.annotations).to_dict()


def _names(logs: list[tuple[Path, dict]]) -> list[str]:
    """Run names: the log's policy checkpoint (or policy), with the log's file name when two
    logs share one, and its folder when they share that too."""
    labels = [(d["eval"].get("policy_checkpoint") or d["eval"].get("policy") or p.stem, p)
              for p, d in logs]  # fmt: skip
    pol = [lab for lab, _ in labels]
    names = [lab if pol.count(lab) == 1 else f"{lab} ({p.stem})" for lab, p in labels]
    names = [
        n if names.count(n) == 1 else f"{lab} ({p.parent.name}/{p.stem})"
        for n, (lab, p) in zip(names, labels, strict=True)
    ]
    return [n if names.count(n) == 1 else f"{n} #{i + 1}" for i, n in enumerate(names)]


def _partial(runs: list[list[store.Episode]]) -> bool:
    """True when any trial scored strictly between 0 and 1: a partial-credit rubric."""
    return any(e.score is not None and 0 < e.score < 1 for eps in runs for e in eps)


def _head_to_head(
    a: list[store.Episode], b: list[store.Episode], scored: bool = False
) -> dict | None:
    ba = [e for e in a if e.cell == BASELINE]
    bb = [e for e in b if e.cell == BASELINE]
    if not {e.task for e in ba} & {e.task for e in bb}:
        return None  # different tasks: a difference in rates would compare the tasks
    names = (a[0].run, b[0].run)
    oa, ob, paired = pair(ba, bb)
    v = compare(oa, ob, paired=paired, names=names)
    out = {
        "run_a": names[0],
        "run_b": names[1],
        "paired": paired,
        "pairs": len(oa) if paired else None,
        "decision": v.decision,
        "diff": v.diff,
        "diff_ci": list(v.diff_ci),
        "p_value": v.p_value,
        "more_trials": v.more_trials,
        "sentence": v.sentence,
        "sequential": None,
    }
    if scored:
        sv, s_paired, s_a, _ = score_verdict(ba, bb, names)
        out["score"] = {
            "paired": s_paired,
            "pairs": len(s_a) if s_paired else None,
            "decision": sv.decision,
            "diff": sv.diff,
            "diff_ci": list(sv.diff_ci),
            "more_trials": sv.more_trials,
            "sentence": sv.sentence,
        }
    sa, sb, total = seed_order_pairs(ba, bb)
    if sa:
        s = sequential_paired(sa, sb, names=names, unit="trials")
        out["sequential"] = {
            "decision": s.decision,
            "stopped_at": s.stopped_at,
            "e_value": s.e_value,
            "pairs_used": len(sa),
            "pairs_total": total,
            "sentence": s.sentence,
        }
    return out


def _ranking(runs: list[list[store.Episode]], metric: str = "success") -> tuple[dict, list[str]]:
    r = rank(from_episodes((e for eps in runs for e in eps), metric=metric))
    places = [
        {
            "policy": p.policy,
            "n": p.n,
            "mean": p.mean,
            "ci": list(p.ci),
            "rank_range": list(p.rank_range),
            "clearly_ahead_of_next": p.separated,
        }
        for p in r.rows
    ]
    width = max(len(p.policy) for p in r.rows)
    on = " on mean score" if metric == "score" else ""
    pairing = "paired by scene and epoch" if r.paired else "unpaired"
    lines = [f"Rank{on} (bootstrap, {pairing}):"]
    for i, p in enumerate(r.rows, 1):
        lo, hi = p.rank_range
        ahead = {None: "", True: "  clearly ahead of the next", False: ""}[p.separated]
        value = (
            f"{p.mean:.2f} ({p.ci[0]:.2f}–{p.ci[1]:.2f}, n={p.n})"
            if metric == "score"
            else f"{p.mean * 100:.0f}% ({p.ci[0] * 100:.0f}–{p.ci[1] * 100:.0f}%, n={p.n})"
        )
        lines.append(
            f"  {i}. {p.policy:<{width}}  {value}  could rank {lo if lo == hi else f'{lo}–{hi}'}"
            f"{ahead}"
        )
    if not r.same_groups:
        lines.append("  These logs ran different tasks, so their means are not comparable.")
    return {"places": places, "paired": r.paired, "same_tasks": r.same_groups}, lines


def _score_fields(eps: list[store.Episode]) -> dict:
    s = mean_score([e for e in eps if e.cell == BASELINE])
    return {"mean_score": s.mean, "score_ci": list(s.ci) if s.ci else None,
            "no_score": s.no_score}  # fmt: skip


def _card(text: str) -> str:
    """`relia report`'s card, worded for these rows: their failure labels are the termination
    reasons the runs stated (no rules ran), and there are no relia rows files to rebuild from."""
    return text.replace(
        "failure labels are rule-based unless reviewed with `relia review`; ",
        "failure labels are the termination reasons each run stated; ",
    ).replace(
        "Rebuild this card from the rows with `relia report ... --markdown`.",
        "Rebuild this card with `inspect-robots analyze relia LOG.json ...`.",
    )


def analyze(logs: Sequence[Any]) -> tuple[str, dict, dict[str, str]]:
    """(text, data, files) for the logs: what `ReliaAnalyzer.analyze` returns, as plain values."""
    runs: list[list[store.Episode]] = []
    source: list[Path] = []
    skipped: list[dict] = []
    loaded: list[tuple[Path, dict]] = []
    for item in logs:
        path = Path(item.path)
        try:
            d = _log_dict(item)
            if not d.get("samples"):
                skipped.append({"log": str(path), "why": "empty: it holds no trials"})
            else:
                d["eval"].get("task")  # a log without its eval spec is not one relia can read
                loaded.append((path, d))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            skipped.append({"log": str(path), "why": f"can't read it ({exc!r})"})
    for (path, d), name in zip(loaded, _names(loaded), strict=True):
        try:
            rows = inspect_robots_rows(d, run=name)
        except (ValueError, KeyError, TypeError) as exc:
            skipped.append({"log": str(path), "why": str(exc)})
            continue
        if rows:
            runs.append(rows)
            source.append(path)
        else:
            skipped.append({"log": str(path), "why": "no scored trials"})
    scored = _partial(runs)
    metric = "score" if scored else "success"
    data: dict[str, Any] = {
        "runs": [
            {
                "run": eps[0].run,
                "log": str(path),
                "policy": eps[0].policy,
                "scorer": eps[0].setup.get("scorer"),
                "k": (r := rate([e for e in eps if e.cell == BASELINE])).k,
                "n": r.n,
                "rate": r.p,
                "ci": list(r.ci),
                **(_score_fields(eps) if scored else {}),
            }
            for eps, path in zip(runs, source, strict=True)
        ],
        "skipped": skipped,
    }
    lines: list[str] = []
    files: dict[str, str] = {}
    if runs:
        with tempfile.TemporaryDirectory() as tmp:
            run_files = []
            for i, eps in enumerate(runs):
                f = Path(tmp) / f"{i}.jsonl"
                store.write(f, eps)
                run_files.append(f)
            lines.append(summary_text(run_files, metric=metric))
            files[CARD] = _card(markdown_card(run_files, metric=metric))
    if len(runs) == 2:
        h = _head_to_head(*runs, scored=scored)
        data["head_to_head"] = h
        if h is None:
            lines.append(
                f"- {runs[0][0].run} and {runs[1][0].run} ran different tasks: not compared."
            )
        else:
            if h["sentence"] not in lines[0]:
                on = " on success" if scored else ""
                lines.append(f"- Head to head{on}: {h['sentence']}")
            if h["sequential"]:
                lines.append(f"- Sequential check: {h['sequential']['sentence']}")
    elif len(runs) > 2:
        data["rank"], rank_lines = _ranking(runs)
        lines += rank_lines
        if scored:
            data["rank_score"], rank_lines = _ranking(runs, "score")
            lines += rank_lines
    for s in skipped:
        lines.append(f"- Skipped {s['log']}: {s['why']}.")
    if not runs:
        lines.append("No scored trials in these logs: nothing to judge.")
    else:
        lines.append(f"The reliability card is in {CARD}.")
    return "\n".join(lines) + "\n", data, files


class ReliaAnalyzer:
    """inspect-robots analyzer `relia`: success intervals, paired verdicts, ranks and a card."""

    name = "relia"

    def analyze(self, logs: Sequence[Any]) -> Any:
        text, data, files = analyze(logs)
        try:
            from inspect_robots.analyzer import Analysis
        except ImportError:
            Analysis = _Analysis
        return Analysis(name=self.name, text=text, data=data, files=files)

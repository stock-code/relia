"""CI gate: does a candidate policy clearly regress against the current one?

A gate that fails at random gets switched off, so it fails only on clear evidence: the
candidate is worse in some cell (shared axis and severity) by a 95% family-wise interval, which
widens with the number of cells checked (Bonferroni). Cells it can't settle are listed, with the
episodes that would settle them, but never fail the build.

With metric="score" each cell compares mean partial credit in [0, 1] (store.score) instead: the
interval of the mean difference (Student's t on paired differences, Welch's when unpaired) at the
same family-wise level.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from relia.core import store
from relia.core.report import cell_name, cells, pair, shared_cells, starts
from relia.core.stats import (
    clustered_paired,
    newcombe_diff,
    newcombe_paired,
    norm_ppf,
    repeats,
    scale_need,
    score_diff,
    signed_points,
    trials_needed,
    trials_needed_paired,
)


@dataclass
class GateResult:
    ok: bool
    lines: list[str] = field(default_factory=list)
    cells: list[dict] = field(default_factory=list)  # the lines as data, for `gate --json`


def gate(
    main: list[store.Episode],
    candidate: list[store.Episode],
    alpha: float = 0.05,
    metric: str = "success",
) -> GateResult:
    cm, cc = cells(main), cells(candidate)
    shared = shared_cells(cm, cc)
    if not shared:
        return GateResult(False, ["no shared cells: run both policies on the same axes"])
    if metric == "score":
        return _gate_scores(cm, cc, shared, alpha)
    z = norm_ppf(1 - alpha / (2 * len(shared)))
    ok, lines, cells_out = True, [], []
    for axis, sev in shared:
        a, b, paired = pair(cm[(axis, sev)], cc[(axis, sev)])
        clusters = starts(cm[(axis, sev)], cc[(axis, sev)]) if paired else None
        pa, pb = sum(a) / len(a), sum(b) / len(b)
        deff = 1.0
        if paired:  # shared seeds: use the pairing, as `compare` does
            both = sum(x and y for x, y in zip(a, b, strict=True))
            only_a = sum(x and not y for x, y in zip(a, b, strict=True))
            only_b = sum(y and not x for x, y in zip(a, b, strict=True))
            lo, hi = newcombe_paired(both, only_a, only_b, len(a) - both - only_a - only_b, z=z)
            if repeats(clusters):  # repeated starting states: count them, not episodes
                lo, hi, deff = clustered_paired(a, b, clusters, z=z)  # type: ignore[arg-type]
        else:
            lo, hi = newcombe_diff(sum(a), len(a), sum(b), len(b), z=z)
        name = cell_name(axis, sev)
        cell = {
            "cell": name, "axis": axis, "severity": sev, "paired": paired,
            "n_main": len(a), "n_candidate": len(b), "k_main": sum(a), "k_candidate": sum(b),
            "rate_main": pa, "rate_candidate": pb, "diff_ci": [lo, hi], "episodes_needed": None,
        }  # fmt: skip
        cells_out.append(cell)
        rates = f"{pa * 100:.0f}% -> {pb * 100:.0f}% (n={len(a)}/{len(b)})"
        diff = f"change {signed_points(lo)} to {signed_points(hi)} points"
        if hi < 0:
            ok = False
            cell["verdict"] = "regression"
            lines.append(f"REGRESSION  {name}: {rates}, {diff}")
        elif lo > 0:
            cell["verdict"] = "better"
            lines.append(f"better      {name}: {rates}, {diff}")
        elif pb < pa:
            need = (
                trials_needed_paired(only_a / len(a), only_b / len(a))
                if paired
                else trials_needed(pa, pb)
            )
            need = scale_need(need, deff)  # repeated starting states carry less information
            if deff == float("inf"):
                more = "; one starting state: more starting states would settle it, not episodes"
            else:
                more = f"; ~{need} episodes each would settle it" if need else ""
                cell["episodes_needed"] = need
            cell["verdict"] = "unsettled"
            lines.append(f"unsettled   {name}: {rates}, {diff}{more}")
        else:
            cell["verdict"] = "ok"
            lines.append(f"ok          {name}: {rates}, {diff}")
    return GateResult(ok, lines, cells_out)


NO_SPREAD_MIN = 30  # episodes per policy before a gap with no spread at all can fail a build


def _gate_scores(cm, cc, shared, alpha: float) -> GateResult:
    """gate on mean score: a cell regresses when its family-wise interval of the mean score
    difference lies below zero."""
    q = 1 - alpha / (2 * len(shared))
    ok, lines, cells_out = True, [], []
    for axis, sev in shared:
        a, b, paired = pair(cm[(axis, sev)], cc[(axis, sev)], value=store.score)
        clusters = starts(cm[(axis, sev)], cc[(axis, sev)]) if paired else None
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        name = cell_name(axis, sev)
        cell = {
            "cell": name, "axis": axis, "severity": sev, "paired": paired,
            "n_main": len(a), "n_candidate": len(b), "mean_main": ma, "mean_candidate": mb,
            "diff_ci": None, "episodes_needed": None,
        }  # fmt: skip
        cells_out.append(cell)
        means = f"mean score {ma:.2f} -> {mb:.2f} (n={len(a)}/{len(b)})"
        if (len(a) if paired else min(len(a), len(b))) < 2:  # no spread to measure
            cell["verdict"] = "unsettled"
            lines.append(f"unsettled   {name}: {means}; 2 or more episodes per policy are needed")
            continue
        _, lo, hi, need = score_diff(a, b, paired, clusters, q)
        cell["diff_ci"] = [lo, hi]
        n = len(a) if paired else min(len(a), len(b))
        if hi - lo == 0 and n < NO_SPREAD_MIN:  # identical gaps: few episodes don't prove it
            cell["verdict"] = "unsettled"
            lines.append(
                f"unsettled   {name}: {means}; the scores have no spread, so {n} episodes "
                f"can't settle it (at least {NO_SPREAD_MIN} per policy are needed)"
            )
            continue
        diff = f"change {signed_points(lo)} to {signed_points(hi)} points"
        if hi < 0:
            ok = False
            cell["verdict"] = "regression"
            lines.append(f"REGRESSION  {name}: {means}, {diff}")
        elif lo > 0:
            cell["verdict"] = "better"
            lines.append(f"better      {name}: {means}, {diff}")
        elif mb < ma:
            more = ""
            if paired and repeats(clusters) and len(set(clusters or [])) < 2:
                more = "; one starting state: more starting states would settle it, not episodes"
            elif need:
                more = f"; ~{need} episodes each would settle it"
                cell["episodes_needed"] = need
            cell["verdict"] = "unsettled"
            lines.append(f"unsettled   {name}: {means}, {diff}{more}")
        else:
            cell["verdict"] = "ok"
            lines.append(f"ok          {name}: {means}, {diff}")
    return GateResult(ok, lines, cells_out)

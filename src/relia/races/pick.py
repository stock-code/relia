"""Before the robot: which of several training checkpoints deserves real-robot time?

Every surviving checkpoint runs on the same seeds, batch by batch. After each batch, a
checkpoint is dropped as soon as another survivor beats it on the paired, anytime-valid test
(stats.e_value_paired) at a threshold corrected for the number of pairs compared (Bonferroni),
so the chance of ever dropping a checkpoint that is not worse is at most alpha overall. It stops
when one is left or the budget runs out; the losers stop costing episodes as soon as they lose.
Runners are passed in, as in race.py, so this imports without torch or simulators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from relia.core import store
from relia.core.report import distinct_prefix
from relia.core.stats import e_value_paired

Runner = Callable[[list[int]], list[store.Episode]]


@dataclass
class Pick:
    survivors: list[str]
    dropped: dict[str, tuple[str, int, float]]  # loser -> (winner, episodes when dropped, evidence)
    rows: dict[str, list[store.Episode]] = field(default_factory=dict)
    sentence: str = ""


def pick(
    runners: dict[str, Runner], seeds: list[int], out: Path | None, batch: int = 10,
    alpha: float = 0.05,
) -> Pick:  # fmt: skip
    names = list(runners)
    k = len(names)
    if k < 2:
        raise ValueError("pick needs at least two checkpoints")
    threshold = (k * (k - 1) / 2) / alpha  # Bonferroni over every pair that could be compared
    rows: dict[str, list[store.Episode]] = {n: [] for n in names}
    alive = list(names)
    dropped: dict[str, tuple[str, int, float]] = {}
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        for n in alive:
            new = runners[n](chunk)
            rows[n] += new
            if out is not None:
                store.append(out / n / "episodes.jsonl", new)
        m = min(distinct_prefix(rows[n]) for n in alive)  # only pairs on new starting states
        wins = {n: [e.success for e in rows[n][:m]] for n in alive}
        for loser in list(alive):
            for winner in alive:
                if winner == loser or loser not in alive:
                    continue
                only_w = sum(w and not lo for w, lo in zip(wins[winner], wins[loser], strict=True))
                only_l = sum(lo and not w for w, lo in zip(wins[winner], wins[loser], strict=True))
                e = e_value_paired(only_w, only_l)
                if only_w > only_l and e >= threshold:
                    dropped[loser] = (winner, m, e)
                    alive.remove(loser)
                    break
        if len(alive) == 1 or m < len(rows[alive[0]]):
            break
    rates = {n: f"{sum(e.success for e in rows[n])}/{len(rows[n])}" for n in names}
    if len(alive) == 1:
        sentence = f"{alive[0]} is the pick ({rates[alive[0]]})."
    else:
        sentence = (
            f"Still tied after the budget: {', '.join(f'{n} ({rates[n]})' for n in alive)}; none "
            "beats another clearly. Any of them is a reasonable pick; more episodes would separate "
            "them only if they differ."
        )
    for n, (w, at, e) in dropped.items():
        sentence += (
            f" Dropped {n} ({rates[n]}) after {at} paired episodes: {w} beat it (evidence {e:.0f})."
        )
    return Pick(alive, dropped, rows, sentence)


def clean_only_note(axis: str, survivors: list[str]) -> str | None:
    """After a pick without stress: a clean winner can still lose to a moved camera or dimmer
    light (on relia's simulated SO-101 pick, the clean winner lost on both), so say so and name
    the races to run before the robot."""
    if axis != "baseline":
        return None
    return (
        f"Checked without stress only. Before the robot, race {', '.join(survivors)} again with "
        "--axis camera_shift and --axis brightness: a clean winner can lose to a moved camera or "
        "dimmer light."
    )

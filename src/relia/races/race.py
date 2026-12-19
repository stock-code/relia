"""Run two policies on the same seeds, batch by batch, until the paired test decides.

The test is anytime-valid (stats.sequential_paired), so checking after every batch costs no
extra false "better" calls; the race spends only the episodes the answer needs, up to a budget.
Runners are passed in, so this module imports without torch or simulators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from relia.core import store
from relia.core.report import distinct_prefix, repeat_note
from relia.core.stats import Sequential, sequential_paired

Runner = Callable[[list[int]], list[store.Episode]]


def race(
    run_a: Runner, run_b: Runner, seeds: list[int], names: tuple[str, str], out: Path,
    batch: int = 10, alpha: float = 0.05,
) -> tuple[Sequential, list[store.Episode], list[store.Episode]]:  # fmt: skip
    """Rows go to out/<name>/episodes.jsonl as each batch finishes, so a stopped race keeps them."""
    a: list[store.Episode] = []
    b: list[store.Episode] = []
    v = sequential_paired([], [], alpha, batch, names)
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        new_a, new_b = run_a(chunk), run_b(chunk)
        store.append(out / names[0] / "episodes.jsonl", new_a)
        store.append(out / names[1] / "episodes.jsonl", new_b)
        a += new_a
        b += new_b
        k = distinct_prefix(a)  # a chunk that replays starting states adds no new evidence
        v = sequential_paired(
            [e.success for e in a[:k]], [e.success for e in b[:k]], alpha, batch, names
        )
        if v.decision != "can't tell yet":
            break
        if k < len(a):
            v = replace(v, sentence=f"{v.sentence} {repeat_note(k, len(a))}")
            break
    return v, a, b

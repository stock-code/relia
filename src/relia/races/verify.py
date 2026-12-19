"""Rerun a random sample of stored batches and check they reproduce, row for row.

Rows reproduce only when rerun in the batches they were made in (batched inference on MPS is not
bit-identical to batch size 1), so the sample is drawn from the stored batches: each cell's
seeds in stored order, cut into `batch`-sized pieces. Runners are passed in; no torch here."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from relia.core import store

Runner = Callable[[tuple[str, float], list[int]], list[store.Episode]]


def batches(eps: list[store.Episode], batch: int) -> list[tuple[tuple[str, float], list[int]]]:
    seeds: dict[tuple[str, float], list[int]] = {}
    for e in eps:
        seeds.setdefault(e.cell, []).append(e.seed)
    return [(c, s[i : i + batch]) for c, s in seeds.items() for i in range(0, len(s), batch)]


@dataclass
class Verified:
    checked: int
    identical: int
    outcome_changed: int
    first_mismatch: tuple[str, float, int] | None
    sentence: str


def _stress(e: store.Episode) -> dict:
    """The stress an episode drew: robot rows keep it under params["stress"] (beside the
    placement), gym rows keep it as their params."""
    return e.params.get("stress") or {} if "placement" in e.params else e.params


def verify(
    eps: list[store.Episode], runner: Runner, sample: int = 3, batch: int = 10, seed: int = 0,
) -> Verified:  # fmt: skip
    pool = batches(eps, batch)
    picked = random.Random(seed).sample(pool, min(sample, len(pool)))
    stored = {(e.cell, e.seed): e for e in eps}
    checked = identical = changed = drew = 0
    first = None
    for cell, seeds in picked:
        for new in runner(cell, seeds):
            old = stored[(cell, new.seed)]
            checked += 1
            # rows stored without a trace (so101-sim before it recorded one) match on the rest
            trace = old.rewards == new.rewards if old.rewards else True
            # and the same stress draw, when the stored row recorded one
            stress = _stress(old) == _stress(new) if _stress(old) else True
            drew += not stress
            same = trace and stress and (new.success, new.steps) == (old.success, old.steps)
            identical += same
            changed += new.success != old.success
            if not same and first is None:
                first = (*cell, new.seed)
    where = f"{len(picked)} of {len(pool)} stored batches"
    if identical == checked:
        sentence = f"Reproduced: {checked} of {checked} rerun episodes matched exactly ({where})."
    else:
        sentence = (
            f"Not reproduced: {identical} of {checked} rerun episodes matched exactly, "
            f"{changed} changed outcome"
            + (f", {drew} drew different stress" if drew else "")
            + f" ({where}; first mismatch {first[0]} seed {first[2]}). "
            "Check `relia compare` for setup differences before trusting these rows."
        )
    return Verified(checked, identical, changed, first, sentence)

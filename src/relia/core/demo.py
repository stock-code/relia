"""`relia demo`: two synthetic runs, so a new user sees every part of a relia report in seconds
on any machine (no GPU, no torch, no simulator). The rows are made up and marked as such in
every row's setup (`source: synthetic-demo`), and the report says so at the top.

Standard library only (and relia's core)."""

from __future__ import annotations

import random
from pathlib import Path

from relia.core import store
from relia.core.taxonomy import classify

SOURCE = "synthetic-demo"
NOTICE = "Synthetic demo data, not a real policy: made up by `relia demo` to show the report."
TASK = "AlohaTransferCube-v0"  # its failure rules label the made-up reward traces
# success rate per (axis, severity): the candidate is better clean and under light, about the
# same under latency
RATES = {
    "current": {("baseline", 0.0): 0.78, ("brightness", 0.5): 0.66, ("brightness", 1.0): 0.30,
                ("latency", 0.5): 0.76, ("latency", 1.0): 0.70},
    "candidate": {("baseline", 0.0): 0.88, ("brightness", 0.5): 0.84, ("brightness", 1.0): 0.58,
                  ("latency", 0.5): 0.84, ("latency", 1.0): 0.74},
}  # fmt: skip
FAILS = [[0, 0, 0], [0, 1, 1, 1], [0, 1, 2, 2, 2], [0, 1, 2, 3, 3], [0, 1, 2, 3, 1]]  # by stage


def episodes(name: str, seed: int = 0) -> list[store.Episode]:
    """One synthetic run: 200 baseline episodes and 60 per stress cell, on shared seeds."""
    rng = random.Random(f"{seed}-{name}")
    out = []
    for (axis, sev), p in RATES[name].items():
        for i in range(200 if axis == "baseline" else 60):
            ok = rng.random() < p
            r = [0, 1, 2, 3, 4] if ok else list(rng.choice(FAILS))
            out.append(
                store.Episode(
                    name, f"synthetic/{name}", "synthetic", TASK, 1000 + i, axis, sev, ok,
                    len(r), r, classify(TASK, r, ok), setup={"source": SOURCE},
                )
            )  # fmt: skip
    return out


def write_demo(out: Path) -> tuple[Path, Path]:
    """The two runs' episodes.jsonl under `out`, replaced (never appended to) on a rerun."""
    paths = []
    for name in RATES:
        p = out / name / "episodes.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        store.write(p, episodes(name))
        paths.append(p)
    return paths[0], paths[1]


FAKE_NOTICE = (
    "Fake robot: outcomes drawn at random by `relia race-real --robot fake` to rehearse a "
    "session, not a policy's result."
)


def _fake(eps) -> bool:
    return any((e.setup or {}).get("robot") == "fake" for e in eps)


def is_synthetic(eps) -> bool:
    """Made-up rows: `relia demo`'s, or a rehearsal on the fake robot."""
    return any((e.setup or {}).get("source") == SOURCE for e in eps) or _fake(eps)


def notices(runs) -> list[str]:
    """What a report must say first about these runs: made-up rows (each kind once), and episodes
    that left no result."""
    from relia.core.completeness import completeness

    runs, out = list(runs), []
    if any(any((e.setup or {}).get("source") == SOURCE for e in eps) for eps in runs):
        out.append(NOTICE)
    if any(_fake(eps) for eps in runs):
        out.append(FAKE_NOTICE)
    for eps in runs:
        out += [w for w in completeness(eps)["warnings"] if w not in out]
    return out

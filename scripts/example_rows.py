"""Write two synthetic runs on shared seeds, for the gate action's self-test: one candidate that
matches main and one that clearly regresses, plus a stress cell of main and same in its own folder
(as `relia pick` stores one). Usage: python scripts/example_rows.py OUT_DIR"""

import random
import sys
from pathlib import Path

from relia.core import store


def run(name: str, p: float, out: Path, seed: int, axis: str = "baseline", sev: float = 0.0):
    rng = random.Random(seed)
    rows = [
        store.Episode(run=name, policy=name, env="example", task="t", seed=s, axis=axis,
                      severity=sev, success=rng.random() < p, steps=1, rewards=[])
        for s in range(1000, 1300)
    ]  # fmt: skip
    (out / name).mkdir(parents=True, exist_ok=True)
    store.append(out / name / "episodes.jsonl", rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    run("main", 0.85, out, 1)
    run("same", 0.85, out, 2)
    run("worse", 0.55, out, 3)
    run("main", 0.7, out / "cells" / "shift", 4, "camera_shift", 0.5)
    run("same", 0.7, out / "cells" / "shift", 5, "camera_shift", 0.5)

"""Write two synthetic runs on shared seeds, for the gate action's self-test: one candidate that
matches main and one that clearly regresses, plus a stress cell of main and same in its own folder
(as `relia pick` stores one), and two IsaacLab-Arena result folders where every episode succeeds
but the second's progress score is clearly lower (metric: score). Usage: python
scripts/example_rows.py OUT_DIR"""

import json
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


def arena(name: str, mean: float, out: Path, seed: int):
    """IsaacLab-Arena's episode_results.jsonl: 8 envs x 8 episodes, all successes."""
    rng = random.Random(seed)
    recs = [
        {"job_name": "pick", "env_id": i % 8, "episode_in_env": i // 8, "seed": 7,
         "success": True, "episode_length": 50,
         "progress": {"overall_score": min(1.0, max(0.0, rng.gauss(mean, 0.1)))}}
        for i in range(64)
    ]  # fmt: skip
    f = out / "arena" / name / "pick" / "episode_results.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    run("main", 0.85, out, 1)
    run("same", 0.85, out, 2)
    run("worse", 0.55, out, 3)
    run("main", 0.7, out / "cells" / "shift", 4, "camera_shift", 0.5)
    run("same", 0.7, out / "cells" / "shift", 5, "camera_shift", 0.5)
    arena("main", 0.85, out, 6)
    arena("lower", 0.6, out, 7)

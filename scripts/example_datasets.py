"""Write small dataset metadata for the audit-datasets Action's self-test, offline: a clean LeRobot
dataset, a clean OpenPI norm_stats.json, and a LeRobot dataset whose action has an idle joint
(std 0, lerobot #5289). Only meta/info.json and meta/stats.json: no episodes, no video.
Usage: python scripts/example_datasets.py OUT_DIR"""

import json
import sys
from pathlib import Path

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
          "wrist_roll.pos", "gripper.pos"]  # fmt: skip


def _stat(std):
    n = len(std)
    return {"mean": [0.0] * n, "std": std, "min": [-50.0] * n, "max": [50.0] * n,
            "count": [1000]}  # fmt: skip


def lerobot(folder: Path, action_std: list[float]):
    info = {"codebase_version": "v3.0", "features": {
        "action": {"dtype": "float32", "shape": [6], "names": JOINTS},
        "observation.state": {"dtype": "float32", "shape": [6], "names": JOINTS},
        "observation.images.front": {"dtype": "video", "shape": [480, 640, 3]},
    }}  # fmt: skip
    stats = {"action": _stat(action_std), "observation.state": _stat([10.0] * 6),
             "observation.images.front": _stat([[[0.2]], [[0.2]], [[0.2]]])}  # fmt: skip
    (folder / "meta").mkdir(parents=True, exist_ok=True)
    (folder / "meta" / "info.json").write_text(json.dumps(info))
    (folder / "meta" / "stats.json").write_text(json.dumps(stats))


def openpi(file: Path):
    s = {"mean": [0.0] * 6, "std": [1.0] * 6, "q01": [-2.0] * 6, "q99": [2.0] * 6}
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"norm_stats": {"state": s, "actions": s}}))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    lerobot(out / "clean", [10.0] * 6)
    openpi(out / "openpi" / "norm_stats.json")
    lerobot(out / "idle_joint", [10.0, 0.0, 10.0, 10.0, 10.0, 10.0])

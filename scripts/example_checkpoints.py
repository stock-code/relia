"""Write two checkpoint folders (config.json only, no weights) for the check-eval Action's
self-test, offline: act_aloha matches lerobot's ALOHA env; smolvla_libero was trained on 256x256
images, which lerobot's LIBERO env doesn't render by default (lerobot #5185).
Usage: python scripts/example_checkpoints.py OUT_DIR"""

import json
import sys
from pathlib import Path


def _image(height: int, width: int) -> dict:
    return {"type": "VISUAL", "shape": [3, height, width]}


CONFIGS = {
    "act_aloha": {
        "type": "act",
        "input_features": {"observation.images.top": _image(480, 640)},
    },
    "smolvla_libero": {
        "type": "smolvla",
        "input_features": {
            "observation.images.image": _image(256, 256),
            "observation.images.image2": _image(256, 256),
        },
    },
}

if __name__ == "__main__":
    for name, config in CONFIGS.items():
        folder = Path(sys.argv[1]) / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(config, indent=1))

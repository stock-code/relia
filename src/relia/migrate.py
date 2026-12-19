"""Make any LeRobot checkpoint loadable by the installed lerobot, converting old ones once.

Most Hub checkpoints (e.g. lerobot/act_aloha_sim_transfer_cube_human) predate lerobot's processor
format and fail to load in 0.7. This converts them with lerobot's own migration script into a
local cache, fixing one quirk it trips on (shape fields stored as lists, lerobot/diffusion_pusht),
and verifies the result, because the converter can fail silently and leave an empty config.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CACHE = Path.home() / ".cache" / "relia" / "models"
PROCESSOR_FILE = "policy_preprocessor.json"


def _is_current_local(path: Path) -> bool:
    return (path / PROCESSOR_FILE).exists() and (path / "config.json").stat().st_size > 0


def _is_current_hub(repo_id: str) -> bool:
    from huggingface_hub import file_exists

    return file_exists(repo_id, PROCESSOR_FILE)


def _patch_list_shapes() -> None:
    from lerobot.policies.diffusion import configuration_diffusion as cd

    if getattr(cd.DiffusionConfig.__post_init__, "_relia_patched", False):
        return
    original = cd.DiffusionConfig.__post_init__

    def post_init(self):
        for name in ("crop_shape", "resize_shape"):
            value = getattr(self, name, None)
            if isinstance(value, list):
                setattr(self, name, tuple(value))
        original(self)

    post_init._relia_patched = True
    cd.DiffusionConfig.__post_init__ = post_init


def convert(source: str, output_dir: Path) -> Path:
    """Run lerobot's converter from `source` (Hub id or dir) into `output_dir`, then verify."""
    from lerobot.processor import migrate_policy_normalization as migrate

    _patch_list_shapes()
    output_dir.mkdir(parents=True, exist_ok=True)
    argv = sys.argv
    sys.argv = ["migrate", "--pretrained-path", str(source), "--output-dir", str(output_dir)]
    try:
        migrate.main()
    finally:
        sys.argv = argv
    weights = list(output_dir.glob("*.safetensors"))
    if not _is_current_local(output_dir) or not any(w.name == "model.safetensors" for w in weights):
        raise RuntimeError(
            f"converting {source} produced an incomplete checkpoint in {output_dir}; "
            "check that it is a LeRobot policy"
        )
    return output_dir


def ensure_current(policy: str, cache: Path = CACHE) -> str:
    """Return a path or Hub id the installed lerobot can load, converting once if needed."""
    local = Path(policy)
    if local.is_dir():
        if _is_current_local(local):
            return policy
        target = cache / re.sub(r"[^A-Za-z0-9_.-]+", "_", str(local.resolve()))
    else:
        if _is_current_hub(policy):
            return policy
        target = cache / policy.replace("/", "__")
    if target.is_dir() and _is_current_local(target):
        return str(target)
    return str(convert(policy, target))

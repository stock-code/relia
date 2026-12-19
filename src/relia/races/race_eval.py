"""Race two lerobot-eval commands on the same seeds, chunk by chunk, until the paired test decides.

Each chunk runs the user's own lerobot-eval command with relia's `--seed`, `--eval.n_episodes`
and `--output_dir`, then imports the output (`relia.core.importer`). `relia.races.race` checks the
anytime-valid paired test after every chunk and stops as soon as it decides, so a clear gap
costs a few chunks instead of a fixed 50 or 500 episodes per task. Standard library only.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from relia.checks.preflight import parse
from relia.core import store
from relia.core.importer import import_eval

RACE_FLAGS = ("--seed", "--eval.n_episodes", "--output_dir")


def _policy(cmd: list[str]) -> str:
    return parse(cmd).get("policy.path") or "unknown"


def eval_runner(cmd: list[str], name: str, env: str, workdir: Path, policy_type: str | None = None):
    """A race runner: given seeds (one contiguous chunk), run lerobot-eval on them and import."""
    clash = [a for a in cmd if a.split("=", 1)[0] in RACE_FLAGS]
    if clash:
        raise ValueError(
            f"race-eval sets {', '.join(RACE_FLAGS)} itself; remove {', '.join(clash)}"
        )
    policy = _policy(cmd)

    def run(seeds: list[int]) -> list[store.Episode]:
        if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
            raise ValueError("lerobot-eval seeds a chunk as start + i: seeds must be contiguous")
        out = Path(workdir) / name / f"seed{seeds[0]}"
        args = [f"--seed={seeds[0]}", f"--eval.n_episodes={len(seeds)}", f"--output_dir={out}"]
        log = out.with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            rc = subprocess.run(
                [*cmd, *args], stdout=f, stderr=subprocess.STDOUT, check=False
            ).returncode
        if rc != 0 or not (out / "eval_info.json").exists():
            raise RuntimeError(
                f"{name}: lerobot-eval failed (exit {rc}) on seeds from {seeds[0]}; see {log}"
            )
        eps = import_eval(out, name, policy, env, seeds[0], policy_type=policy_type)
        return sorted(eps, key=lambda e: (e.seed, e.task))  # seed by seed, as compare replays it

    return run

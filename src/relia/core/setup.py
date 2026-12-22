"""What produced a row: code, library versions, device and batch size.

Rollouts are deterministic for one setup, but numbers on MPS and in sampling policies (VLAs,
diffusion) can move when the setup changes. Every row records its setup so a comparison can say
whether two runs differ in policy only, or in setup too. Standard library only."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata
from pathlib import Path

LIBS = ("lerobot", "torch", "mujoco", "gymnasium")


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _relia_code() -> str | None:
    """Short commit of the relia checkout, "+dirty" when the package has uncommitted changes."""
    here = Path(__file__).resolve().parents[1]  # the relia package, not just core/
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
            timeout=5, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True,
            text=True, timeout=5, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return _version("relia-robotics")
    return sha + ("+dirty" if dirty else "")


def pick_device(requested: str = "auto") -> str:
    """ "auto" → cuda, then mps, then cpu, whichever this machine has; anything else is kept.
    Imports torch only for "auto", so the core stays importable without it."""
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


POLICY_KEYS = {"instruction"}  # part of the policy being tested, not of the setup around it
# measurements, not setup: the camera view against training (measured each session, so a
# resumed session differs by noise; race-real stops on a real change before the arm moves) and
# the demos each command is checked against (--demos only measures; commands are sent unchanged)
MEASURED_KEYS = {"view", "envelope_demos"}
# names one run, not how it ran: two runs of the same setup always differ here
RUN_ID_KEYS = {"eval_id"}
NOT_SETUP = POLICY_KEYS | MEASURED_KEYS | RUN_ID_KEYS
# what a row was made with that can change how it runs: a change here is flagged by verify,
# compare and resumed sessions. Every key a command records is in SETUP_KEYS or NOT_SETUP
# (tests/test_setup_keys.py fails on a new key in neither, so each one is a decision)
SETUP_KEYS = {
    "relia", *LIBS, "python", "machine", "device", "batch",  # collect()
    "robot", "robot_id", "sim_size", "max_s", "fps", "policy_seed", "stress_seed",  # robots
    "source", "inspect_robots_version", "eval_seed", "embodiment", "simulated",  # imported
    "environment_id", "environment_revision", "scorer", "threshold",
    "benchmark", "harness_version", "partial",  # vla-evaluation-harness
}  # fmt: skip


def collect(device: str, batch: int, instruction: str | None = None) -> dict:
    s: dict = {"relia": _relia_code(), "instruction": instruction}
    s |= {lib: _version(lib) for lib in LIBS}
    s |= {
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "device": device,
        "batch": batch,
    }
    return s


def _values(eps) -> dict[str, list]:
    seen: dict[str, list] = {}
    for e in eps:
        for k, v in (e.setup or {}).items():
            if v not in seen.setdefault(k, []):
                seen[k].append(v)
    return seen


def differences(a, b) -> list[str]:
    """Plain lines naming what differs between two runs' setups (empty when they match)."""
    out = []
    for eps in (a, b):
        if eps and any(not e.setup for e in eps):
            out.append(f"setup not recorded for {eps[0].run}")
    if out:
        return out
    va, vb = _values(a), _values(b)
    for eps, vals in [(a, va)] + ([(b, vb)] if b is not a else []):
        mixed = [
            f"{k} {', '.join(map(str, v))}"
            for k, v in vals.items()
            if len(v) > 1 and k not in NOT_SETUP
        ]
        if mixed:
            out.append(f"{eps[0].run} mixes setups: {'; '.join(mixed)}")
    if out:
        return out
    for k in sorted((set(va) | set(vb)) - NOT_SETUP):
        x, y = va.get(k, [None])[0], vb.get(k, [None])[0]
        if x != y:
            out.append(f"{k} {x} vs {y}")
    return out


def changed_since(eps, now: dict) -> list[str]:
    """Setup fields that differ between stored rows and the setup about to rerun them."""
    then = _values(eps)
    if not then:
        return ["the rows did not record their setup"]
    return [
        f"{k} {', '.join(map(str, then[k]))} then, {now.get(k)} now"
        for k in sorted(set(then) - NOT_SETUP)
        if then[k] != [now.get(k)]
    ]

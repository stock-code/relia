"""Failure clips for robot runs (the simulated SO-101), kept the way gym runs keep theirs: every
other frame, downscaled by whole steps to about 320 px wide, as an .mp4 in <run>/clips/.
numpy only; the video writer is passed in (lerobot's), so this imports without torch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

MODES = ("none", "failures", "all")


def wanted(mode: str, ok: bool) -> bool:
    """Does an episode with this outcome get a clip under `--clips mode`?"""
    if mode not in MODES:
        raise ValueError(f"--clips is one of {', '.join(MODES)}, not {mode!r}")
    return mode == "all" or (mode == "failures" and not ok)


class Recorder:
    """Frames of one episode, kept while it runs."""

    def __init__(self, every: int = 2, max_width: int = 320):
        self.every, self.max_width = every, max_width
        self.frames: list[np.ndarray] = []
        self._i = 0

    def add(self, frame: np.ndarray) -> None:
        if self._i % self.every == 0:
            step = -(-frame.shape[1] // self.max_width)  # ceiling: 320 px -> 1, 640 px -> 2
            # a copy: a camera may refill the same buffer every step
            self.frames.append(np.array(frame[::step, ::step], copy=True, order="C"))
        self._i += 1

    def save(self, run_dir: Path, axis: str, severity: float, index: int, fps: int,
             write: Callable) -> str | None:  # fmt: skip
        """Write the clip; returns its path relative to the run folder (as rows store it)."""
        if not self.frames:
            return None
        rel = f"clips/{axis}_{severity:g}_{index}.mp4"
        (Path(run_dir) / "clips").mkdir(parents=True, exist_ok=True)
        write(str(Path(run_dir) / rel), np.stack(self.frames), max(1, fps // self.every))
        return rel

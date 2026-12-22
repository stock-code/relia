"""One JSON line per episode. Plain, appendable, diffable, and enough to rebuild every number."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

UNLABELLED = "unlabelled"


def cell_key(axis: str, severity: float) -> tuple[str, float]:
    return axis, round(float(severity), 4)


@dataclass
class Episode:
    run: str  # run name, e.g. "act_transfer_cube"
    policy: str  # checkpoint id or path
    env: str  # lerobot env type, e.g. "aloha"
    task: str  # e.g. "AlohaTransferCube-v0"
    seed: int  # env reset seed; equal seeds pair episodes across policies
    axis: str  # stress axis, "baseline" for none
    severity: float  # 0 for baseline
    success: bool
    steps: int
    rewards: list[float]  # per-step reward trace
    label: str | None = None  # failure label (taxonomy), None on success
    clip: str | None = None  # path to an mp4, relative to the run folder
    params: dict = field(default_factory=dict)  # perturbation parameters actually used
    wall_s: float = 0.0  # wall time for this episode's batch share
    # Recorded by relia for tasks with a contact object (None: not recorded for this row).
    contact_hold: int | None = None  # longest run of steps any robot part touched the object
    moved_mm: float | None = None  # furthest the object moved across the table
    setup: dict = field(default_factory=dict)  # code, versions, device, batch (relia.core.setup)
    # partial credit in [0, 1] (stage progress, a scorer's value); None: only success was recorded
    score: float | None = None

    @property
    def cell(self) -> tuple[str, float]:
        """(axis, severity): the condition this episode ran under; every comparison is per cell."""
        return cell_key(self.axis, self.severity)

    @property
    def slot(self) -> tuple:
        """What two runs must share for their episodes to pair: task, seed and, on a robot, the
        placement (two sessions with different schedules reuse seed numbers on other spots)."""
        pl = self.params.get("placement")
        return (self.task, self.seed, tuple(sorted(pl.items())) if pl else ())

    @property
    def label_text(self) -> str:
        return self.label or UNLABELLED


def _row(e: Episode) -> str:
    """One JSON line; `score` only when recorded, so older relia versions still read the rows."""
    d = asdict(e)
    if d.get("score") is None:
        d.pop("score", None)
    return json.dumps(d)


def append(path: Path, episodes: Iterable[Episode]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a") as f:
        for e in episodes:
            f.write(_row(e) + "\n")
            n += 1
    return n


def write(path: Path, episodes: Iterable[Episode]) -> None:
    """Replace a run's rows (used when rules change); atomic, so a crash never loses rows."""
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for e in episodes:
            f.write(_row(e) + "\n")
    tmp.replace(path)


class BadRows(ValueError):
    """A rows file relia can't read: the message names the file and line."""


def score(e: Episode) -> float:
    """The row's partial credit in [0, 1]; success as 1 or 0 when it recorded no score."""
    return float(e.score) if e.score is not None else (1.0 if e.success else 0.0)


def _check_score(v) -> None:
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, int | float) or not 0.0 <= v <= 1.0:
        raise ValueError(f"score must be a number from 0 to 1, got {v!r}")


def read(path: Path) -> list[Episode]:
    """Rows from an episodes.jsonl file, or from the run folder that holds one."""
    if path.is_dir():
        path = path / "episodes.jsonl"
    out = []
    with path.open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError(f"a row is a JSON object, not {type(row).__name__}")
                _check_score(row.get("score"))
                out.append(Episode(**row))
            except (ValueError, TypeError) as e:  # bad JSON, or not relia's row shape
                raise BadRows(f"{path}:{i}: not a relia row ({e})") from None
    return out

"""The envs and stress axes relia knows, as plain data (no numpy or gymnasium, so it loads fast)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Axis:
    what: str  # plain description at severity 1
    kind: str  # "camera" | "motor" | "world"


AXES = {
    "brightness": Axis("60% darker camera image", "camera"),
    "noise": Axis("sensor noise, sigma 40 grey levels", "camera"),
    "occlusion": Axis("a grey patch covering 35% of the image width", "camera"),
    "camera_shift": Axis("camera image shifted by 12% of its width", "camera"),
    "camera_rotate": Axis("camera tilted 20 degrees about its view axis", "camera"),
    "camera_zoom": Axis("camera 30% closer: the view magnified 1.3x about its centre", "camera"),
    "action_noise": Axis("noise on every motor command", "motor"),
    "latency": Axis("commands arrive 100 ms late", "motor"),
    "object_shift": Axis("object placed up to 5 cm outside its usual spot", "world"),
}


def parse_axes(spec: str) -> tuple[str, ...]:
    """The axes in a stress spec, in AXES order: "baseline" is none, "brightness" one,
    "camera_shift+brightness" two (one shared severity). Unknown, repeated or empty parts, and
    baseline mixed with an axis, are refused."""
    if spec == "baseline":
        return ()
    parts = spec.split("+")
    bad = [p for p in parts if p not in AXES]
    if bad:
        raise ValueError(f"unknown axis {bad[0]!r} in {spec!r}; known: {', '.join(AXES)}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"axis repeated in {spec!r}")
    return tuple(a for a in AXES if a in parts)


def axis_name(spec: str) -> str:
    """The stored name of a stress spec: its axes joined by "+" in AXES order, so
    "camera_shift+brightness" and "brightness+camera_shift" are one cell."""
    return "+".join(parse_axes(spec)) or "baseline"


def axis_description(spec: str) -> str:
    """What a stress spec does at severity 1: each axis's description, joined by " + " in AXES
    order. "" for baseline or a name relia doesn't know (old or custom rows)."""
    try:
        return " + ".join(AXES[a].what for a in parse_axes(spec))
    except ValueError:
        return ""


def axis_label(spec: str) -> str:
    """A stress spec for people: "brightness+camera_shift" -> "brightness + camera shift"."""
    return spec.replace("_", " ").replace("+", " + ")


@dataclass(frozen=True)
class EnvSpec:
    """Everything relia needs to know about one lerobot env family, in one place."""

    config: str  # lerobot.envs.configs class name
    fps: int  # control rate, for time-based axes (latency)
    action_scale: float  # action noise sigma at severity 1, in this env's action units
    shifts_objects: bool  # supports the object_shift axis


ENVS = {
    "aloha": EnvSpec("AlohaEnvConfig", fps=50, action_scale=0.06, shifts_objects=True),
    "pusht": EnvSpec("PushtEnvConfig", fps=10, action_scale=25.0, shifts_objects=False),
}

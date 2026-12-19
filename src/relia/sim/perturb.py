"""Stress axes: controlled changes between the world and the policy, at a chosen severity.

Each axis is a gymnasium wrapper on one environment at the observation/action boundary, so it works
for any env without touching the simulator: what the camera sees (light, noise, occlusion, a
shifted camera) and what the motors do (action noise, control latency). One physics axis, object
placement, uses the ALOHA env's own pose sampler. Severity runs 0..1; severity 0 is an exact no-op,
so a stress run at 0 reproduces the baseline. Random draws are seeded by the episode seed, so two
policies see identical perturbations on the same seed.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import Any

import numpy as np

from relia.core.axes import AXES, ENVS, axis_name, parse_axes

try:  # the core must import without gymnasium (CI); wrappers need it
    import gymnasium as gym

    _Wrapper = gym.Wrapper
except ImportError:  # pragma: no cover
    gym = None
    _Wrapper = object


class _Relay(_Wrapper):
    """Base for relia's wrappers. Gymnasium wrappers don't forward attributes, and lerobot reads
    the language instruction with `env.call("task_description")`, so an outer wrapper would hide
    it and a VLA would get an empty prompt. Relay the instruction from the env underneath."""

    @property
    def task_description(self) -> str:
        return self.env.get_wrapper_attr("task_description")

    @property
    def task(self) -> str:
        return self.env.get_wrapper_attr("task")


def _map_images(obs: Any, fn) -> Any:
    """Apply fn to every HxWx3 uint8 image inside a (nested) observation."""
    if isinstance(obs, dict):
        return {k: _map_images(v, fn) for k, v in obs.items()}
    if (
        isinstance(obs, np.ndarray)
        and obs.dtype == np.uint8
        and obs.ndim == 3
        and obs.shape[-1] == 3
    ):
        return fn(obs)
    return obs


class Perturb(_Relay):
    """One stress axis, or several joined by "+", at one severity on a single env."""

    def __init__(self, env, axis: str, severity: float, family: str):
        super().__init__(env)
        self.parts = parse_axes(axis)
        if family not in ENVS:
            raise ValueError(f"unknown env {family!r}; known: {', '.join(ENVS)}")
        self.axis, self.severity, self.family = axis_name(axis), float(severity), family
        self.rng = np.random.default_rng(0)
        self.queue: deque = deque()
        self.params: dict = {}

    @property
    def active(self) -> bool:
        return bool(self.parts) and self.severity > 0

    def _on(self, axis: str) -> bool:
        return self.active and axis in self.parts

    def _p(self, axis: str) -> dict:
        """This episode's parameters for one axis (flat for a single axis, as rows store them)."""
        return self.params if len(self.parts) == 1 else self.params[axis]

    def reset(self, *, seed: int | None = None, options=None):
        spec = ENVS[self.family]
        shift = self._on("object_shift") and spec.shifts_objects
        if shift:
            off = shift_offset(seed, self.severity)
            with _shifted_samplers(off):  # gym_aloha draws object poses inside reset
                obs, info = self.env.reset(seed=seed, options=options)
        else:
            obs, info = self.env.reset(seed=seed, options=options)
        self.rng = np.random.default_rng(10_000 + (seed or 0))
        self.queue.clear()
        drawn = {}
        for ax in self.parts or ("baseline",):
            if ax == "object_shift" and shift:
                drawn[ax] = {"dx_cm": round(float(off[0]) * 100, 2),
                             "dy_cm": round(float(off[1]) * 100, 2)}  # fmt: skip
            else:
                drawn[ax] = draw_params(ax, self.severity, self.rng, spec.fps, spec.action_scale)
        self.params = next(iter(drawn.values())) if len(drawn) == 1 else drawn
        return self._obs(obs), info

    def step(self, action):
        if self._on("action_noise"):
            sigma = self._p("action_noise")["sigma"]
            action = action + self.rng.normal(0, sigma, size=np.shape(action))
        if self._on("latency") and self._p("latency")["steps"] > 0:
            # The env executes the command sent k steps ago; until then it holds the first one.
            self.queue.append(np.array(action, copy=True))
            action = (
                self.queue.popleft()
                if len(self.queue) > self._p("latency")["steps"]
                else self.queue[0]
            )
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(obs), reward, terminated, truncated, info

    # ------------------------------------------------------------------ images
    def _obs(self, obs):
        cams = [a for a in self.parts if AXES[a].kind == "camera"] if self.active else []
        if not cams:
            return obs
        return _map_images(obs, lambda img: _camera(img, cams, self._p, self.rng))


def _camera(img: np.ndarray, axes: list[str], params, rng) -> np.ndarray:
    """Every camera axis in turn, in AXES order."""
    for ax in axes:
        img = perturb_image(img, ax, params(ax), rng)
    return img


def draw_params(axis: str, s: float, rng, fps: int, action_scale: float) -> dict:
    """One episode's stress parameters at severity `s`, drawn from the episode's seeded rng."""
    if axis == "occlusion":
        return {"size": 0.35 * s, "x": float(rng.random()), "y": float(rng.random())}
    if axis == "camera_shift":
        return {"dx": 0.12 * s * float(rng.choice([-1, 1]))}
    if axis == "camera_rotate":
        return {"degrees": 20 * s * float(rng.choice([-1, 1]))}
    if axis == "camera_zoom":
        return {"scale": round(1 + 0.3 * s, 6)}
    if axis == "latency":
        return {"steps": round(s * 0.1 * fps)}
    if axis == "brightness":
        return {"factor": 1 - 0.6 * s}
    if axis == "noise":
        return {"sigma": 40 * s}
    if axis == "action_noise":
        return {"sigma": action_scale * s}
    return {}


def perturb_image(img: np.ndarray, axis: str, params: dict, rng) -> np.ndarray:
    """One camera image under a camera axis (uint8 HxWx3 in, uint8 out)."""
    h, w, _ = img.shape
    out = img.astype(np.float32)
    if axis == "brightness":
        out *= params["factor"]
    elif axis == "noise":
        out += rng.standard_normal(out.shape, dtype=np.float32) * params["sigma"]
    elif axis == "occlusion":
        side = int(params["size"] * w)
        if side:
            y0 = int(params["y"] * (h - side))
            x0 = int(params["x"] * (w - side))
            out[y0 : y0 + side, x0 : x0 + side] = 127
    elif axis == "camera_shift":
        dx = round(params["dx"] * w)
        out = np.roll(out, dx, axis=1)
        if dx > 0:
            out[:, :dx] = 0
        elif dx < 0:
            out[:, dx:] = 0
    elif axis in ("camera_rotate", "camera_zoom"):
        deg, scale = params.get("degrees", 0.0), params.get("scale", 1.0)
        if deg or scale != 1:
            out = warp(out, np.radians(deg), scale)
    return np.clip(out, 0, 255).astype(np.uint8)


def warp(img: np.ndarray, theta: float, scale: float) -> np.ndarray:
    """Turn the view counter-clockwise by theta and magnify it by scale, both about the image
    centre (bilinear); pixels from outside the original frame are black."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = (xx - cx) / scale, (yy - cy) / scale  # output offset, before magnifying
    c, s = np.cos(theta), np.sin(theta)
    # Counter-clockwise on screen (y down): source = R(theta) applied to the output offset.
    sx, sy = cx + c * u - s * v, cy + s * u + c * v
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    x0 = np.clip(np.floor(sx).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(sy).astype(int), 0, h - 2)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bot = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    out = top * (1 - fy) + bot * fy
    out[~inside] = 0
    return out.astype(np.float32)


def shift_offset(seed: int | None, severity: float) -> np.ndarray:
    """Seeded (dx, dy) in metres, up to 5 cm * severity, the same for every policy on a seed."""
    rng = np.random.default_rng(20_000 + (seed or 0))
    ang = rng.uniform(0, 2 * np.pi)
    r = 0.05 * severity * np.sqrt(rng.uniform(0.25, 1))
    return np.array([r * np.cos(ang), r * np.sin(ang)])


@contextmanager
def _shifted_samplers(off: np.ndarray):
    """Move ALOHA's sampled object poses by `off` while the block runs."""
    import gym_aloha.env as genv

    orig_box, orig_ins = genv.sample_box_pose, genv.sample_insertion_pose

    def box(seed=None):
        pose = np.array(orig_box(seed), dtype=float)
        pose[:2] += off
        return pose

    def ins(seed=None):
        peg, socket = (np.array(p, dtype=float) for p in orig_ins(seed))
        peg[:2] += off
        socket[:2] += off
        return peg, socket

    genv.sample_box_pose, genv.sample_insertion_pose = box, ins
    try:
        yield
    finally:
        genv.sample_box_pose, genv.sample_insertion_pose = orig_box, orig_ins


def _sub_envs_attr(venv) -> str:
    # gymnasium SyncVectorEnv keeps `envs`; lerobot 0.7's LocalVectorEnv keeps `_envs` (built lazily
    # from `_env_fns`, raw gym envs whose observations it converts afterwards).
    return "_envs" if hasattr(venv, "_env_fns") else "envs"


def _wrap_each(venv, make) -> None:
    """Wrap each raw sub-env in place with `make(env)`: built ones now, the rest when built."""
    if hasattr(venv, "_env_fns"):
        venv._env_fns = [(lambda fn=fn: make(fn())) for fn in venv._env_fns]
    attr = _sub_envs_attr(venv)
    setattr(venv, attr, [make(e) for e in getattr(venv, attr, [])])


def wrap_vector_env(venv, axis: str, severity: float, family: str):
    """Apply a stress axis to every sub-env (a no-op for baseline)."""
    if axis == "baseline":
        return venv
    _wrap_each(venv, lambda e: e if isinstance(e, Perturb) else Perturb(e, axis, severity, family))
    return venv


class Instruction(_Wrapper):
    """Override the language instruction a sub-env reports (lerobot reads `task_description`)."""

    def __init__(self, env, text: str):
        super().__init__(env)
        self.text = text

    @property
    def task_description(self) -> str:
        return self.text

    @property
    def task(self) -> str:
        return self.text


def set_instruction(venv, text: str | None):
    """Give every sub-env this instruction; None leaves the env's own one in place."""
    if text:
        _wrap_each(venv, lambda e: Instruction(e, text))
    return venv


def check_instruction(venv, text: str | None) -> None:
    """Fail before a run if lerobot would not read `text` from the built sub-envs."""
    if not text:
        return
    for e in getattr(venv, _sub_envs_attr(venv), []):
        got = getattr(e, "task_description", None)
        if got != text:
            raise RuntimeError(
                f"the policy would not see the instruction: sub-env reports {got!r}, expected "
                f"{text!r}; a wrapper is hiding task_description"
            )


def _find(env, cls):
    while env is not None and not isinstance(env, cls):
        env = getattr(env, "env", None)
    return env


def _find_perturb(env) -> Perturb | None:
    return _find(env, Perturb)


def robot_touching(env, obj) -> bool:
    """Is any part of either robot arm touching the task's object right now? (gym_aloha state.)

    gym_aloha's reward only checks one finger per arm, so a push with the palm or the other finger
    reads as no contact; this checks every geom whose body belongs to an arm (`vx300s_*`).
    `obj` is one geom name, or for a task with several parts a tuple of parts, each a tuple of
    geom names that count as that part (insertion: the peg, and any of the socket's walls); then
    every part must be touched at once, as the reward's own stage requires.
    """
    physics = env.unwrapped._env.physics
    model, data = physics.model, physics.data
    parts = [(obj,)] if isinstance(obj, str) else [(p,) if isinstance(p, str) else p for p in obj]
    targets = [{model.name2id(g, "geom") for g in part} for part in parts]
    touched = [False] * len(targets)
    for i in range(data.ncon):
        g1, g2 = data.contact[i].geom1, data.contact[i].geom2
        for k, ids in enumerate(targets):
            other = g2 if g1 in ids else g1 if g2 in ids else None
            if other is not None:
                body = model.id2name(model.geom_bodyid[other], "body") or ""
                touched[k] = touched[k] or body.startswith("vx300s")
    return all(touched)


def object_xy(env, obj):
    """Where the task's object sits on the table (x, y, metres); for several parts, the first."""
    while not isinstance(obj, str):
        obj = obj[0]
    physics = env.unwrapped._env.physics
    return np.array(physics.data.geom_xpos[physics.model.name2id(obj, "geom")][:2], dtype=float)


class Contact(_Relay):
    """Record, each step, whether the robot touches an object and how far it has moved.

    Contacts are read once per control step, after ~10 physics sub-steps, so a quick knock between
    reads leaves no contact; the object having moved across the table still proves it was touched.
    """

    def __init__(self, env, obj: str, touching=robot_touching, where=object_xy):
        super().__init__(env)
        self.obj, self.touching, self.where = obj, touching, where
        self.trace: list[bool] = []
        self.moved: list[float] = []  # metres from the start position, per step
        self.start = None

    def reset(self, *, seed: int | None = None, options=None):
        out = self.env.reset(seed=seed, options=options)
        self.trace, self.moved = [], []
        self.start = self.where(self.env, self.obj)
        return out

    def step(self, action):
        out = self.env.step(action)
        self.trace.append(bool(self.touching(self.env, self.obj)))
        shift = self.where(self.env, self.obj) - self.start
        self.moved.append(float(np.hypot(*shift)))
        return out


def watch_contact(venv, obj: str | None, touching=robot_touching, where=object_xy) -> None:
    """Record robot contact with `obj` on every sub-env; a no-op when the task has none."""
    if obj:
        _wrap_each(venv, lambda e: Contact(e, obj, touching, where))


def contact_traces(venv) -> list[tuple[list[bool], list[float]] | None]:
    """Each sub-env's (contact per step, metres moved per step), or None where not recorded."""
    out = []
    for e in getattr(venv, _sub_envs_attr(venv), []):
        c = _find(e, Contact)
        out.append((list(c.trace), list(c.moved)) if c is not None else None)
    return out


def episode_params(venv) -> list[dict]:
    """The stress parameters each sub-env drew this episode ({} where no stress applies)."""
    out = []
    for e in getattr(venv, _sub_envs_attr(venv), []):
        p = _find_perturb(e)
        out.append(dict(p.params) if p is not None else {})
    return out


# Severity-1 motor noise on the SO-101 (degrees per joint, gripper in its 0-100 units), and its
# control rate; the other axes use the same severity-1 sizes as every env.
SO101_ACTION_SCALE = 3.0
SO101_FPS = 30


def placement_seed(placement: dict, index: int | None = None) -> int:
    """A seed fixed by the pair (its index and placement), so every policy and a rerun draw the
    same stress, and two pairs that share a placement don't. Without an index, the placement
    alone (how rows made before 25 Nov 2026 were seeded)."""
    import json
    import zlib

    key = placement if index is None else [index, placement]
    return zlib.crc32(json.dumps(key, sort_keys=True).encode())


class StressedRobot:
    """One stress axis (or several joined by "+") on a robot with lerobot's interface
    (`get_observation`, `send_action`), e.g. the simulated SO-101: camera axes change the images
    it returns, motor axes the commands it receives, `object_shift` moves the box from its
    placement by up to 5 cm. Severity 0 is an exact no-op. Everything else is passed through to
    the robot underneath."""

    takes_index = True  # the driver passes the pair index to start_episode

    def __init__(self, robot, axis: str, severity: float, fps: int | None = None,
                 action_scale: float = SO101_ACTION_SCALE, by_pair: bool = True):  # fmt: skip
        self.parts = parse_axes(axis)
        self.robot, self.axis, self.severity = robot, axis_name(axis), float(severity)
        self.fps = fps or getattr(robot, "fps", SO101_FPS)  # latency is in steps at this rate
        self.action_scale, self.by_pair = action_scale, by_pair
        self.rng = np.random.default_rng(0)
        self.queue: deque = deque()
        self.params: dict = {}

    @property
    def active(self) -> bool:
        return bool(self.parts) and self.severity > 0

    def _on(self, axis: str) -> bool:
        return self.active and axis in self.parts

    def _p(self, axis: str) -> dict:
        """This episode's parameters for one axis (flat for a single axis, as rows store them)."""
        return self.params if len(self.parts) == 1 else self.params[axis]

    def __getattr__(self, name):
        if name == "robot":  # not set yet (copy, pickle): don't recurse
            raise AttributeError(name)
        return getattr(self.robot, name)

    def start_episode(self, seed: int | None = None, placement: dict | None = None,
                      index: int | None = None) -> None:  # fmt: skip
        placement = dict(placement or {})
        key = placement_seed(placement, index if self.by_pair else None)
        self.rng = np.random.default_rng(10_000 + key)
        self.queue.clear()
        drawn = {}
        for ax in self.parts if self.active else ():
            if ax == "object_shift":
                off = shift_offset(key, self.severity) * 1000  # mm
                placement["x_mm"] = placement.get("x_mm", 100.0) + float(off[0])
                placement["y_mm"] = placement.get("y_mm", 100.0) + float(off[1])
                drawn[ax] = {"dx_cm": round(float(off[0]) / 10, 2),
                             "dy_cm": round(float(off[1]) / 10, 2)}  # fmt: skip
            else:
                drawn[ax] = draw_params(ax, self.severity, self.rng, self.fps, self.action_scale)
        self.params = next(iter(drawn.values())) if len(drawn) == 1 else drawn
        self.robot.start_episode(seed=seed, placement=placement)

    def get_observation(self) -> dict:
        obs = self.robot.get_observation()
        cams = [a for a in self.parts if AXES[a].kind == "camera"] if self.active else []
        if not cams:
            return obs
        return _map_images(obs, lambda img: _camera(img, cams, self._p, self.rng))

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        sent = action
        if self._on("action_noise"):
            sigma = self._p("action_noise")["sigma"]
            sent = {k: v + float(self.rng.normal(0, sigma)) for k, v in action.items()}
        if self._on("latency") and self._p("latency")["steps"] > 0:
            steps = self._p("latency")["steps"]
            self.queue.append(dict(sent))
            sent = self.queue.popleft() if len(self.queue) > steps else self.queue[0]
        return self.robot.send_action(sent)

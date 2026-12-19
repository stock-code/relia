"""Speed-ups for simulators that change nothing the policy sees or the physics does.

gym_aloha's task renders three 640x480 cameras every step ("top", "angle", "front_close"), but
its env only returns "top" (gym_aloha/env.py). Skipping the other two cuts the render work
that dominates an ALOHA episode. Rendering never touches the physics state, so rows stay
bit-identical; tests and a rerun check this."""

from __future__ import annotations

import numpy as np

UNUSED = ("angle", "front_close")


def top_camera_only(task_cls) -> None:
    """Patch `task_cls.get_observation` so cameras the env discards get a blank placeholder."""
    orig = task_cls.get_observation
    if getattr(orig, "_relia_top_only", False):
        return

    def get_observation(self, physics):
        real = physics.render

        def render(*args, camera_id=-1, height=240, width=320, **kwargs):
            if camera_id in UNUSED:
                return np.zeros((height, width, 3), np.uint8)
            return real(*args, camera_id=camera_id, height=height, width=width, **kwargs)

        physics.render = render
        try:
            return orig(self, physics)
        finally:
            del physics.render

    get_observation._relia_top_only = True
    task_cls.get_observation = get_observation


def speed_up(env_type: str) -> None:
    """Apply the speed-ups for one env family (call before building envs)."""
    if env_type == "aloha":
        from gym_aloha.tasks import sim

        top_camera_only(sim.BimanualViperXTask)

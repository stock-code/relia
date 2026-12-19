"""Tester: the ALOHA speed-up renders only the camera the env returns, and leaves physics alone.

Profile 2026-11-16 (ACT, batch of 10, M1 Pro): ~5 s per episode, about 80% of it MuJoCo
rendering; gym_aloha renders three 640x480 cameras per step and its env returns only "top"."""

import numpy as np

from relia.sim.fastsim import top_camera_only


class FakePhysics:
    def __init__(self):
        self.calls = []

    def render(self, height=240, width=320, camera_id=-1):
        self.calls.append(camera_id)
        return np.full((height, width, 3), 7, np.uint8)


class FakeTask:
    def get_observation(self, physics):
        return {
            "images": {
                "top": physics.render(height=48, width=64, camera_id="top"),
                "angle": physics.render(height=48, width=64, camera_id="angle"),
                "vis": physics.render(height=48, width=64, camera_id="front_close"),
            }
        }


def test_only_the_top_camera_is_rendered_and_render_is_restored():
    top_camera_only(FakeTask)
    top_camera_only(FakeTask)  # applying twice is harmless
    p = FakePhysics()
    obs = FakeTask().get_observation(p)
    assert p.calls == ["top"]
    assert (obs["images"]["top"] == 7).all()
    assert obs["images"]["angle"].shape == (48, 64, 3)  # placeholder, never read by the env
    assert "render" not in vars(p)  # the instance is left as it was
    p.render(camera_id="angle")
    assert p.calls == ["top", "angle"]  # other callers (clips) still render any camera

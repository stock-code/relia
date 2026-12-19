import numpy as np

from relia.sim.run import _frames_cb


class FakeVenv:
    def __init__(self, size):
        self.size = size

    def call(self, name):
        assert name == "render"
        return [np.zeros((self.size, self.size, 3), np.uint8)]


def test_clips_keep_small_renders_at_full_size():
    # PushT renders 96 px; halving it gave unreadable 48 px clips in the first real report.
    for size, expected in [(96, 96), (480, 240), (640, 320)]:
        frames: list = []
        _frames_cb(frames, every=1)(FakeVenv(size))
        assert frames[0][0].shape[1] == expected

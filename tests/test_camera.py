"""The camera thread: a frozen stream (repeated identical frames) must not look like new frames."""
import time

import numpy as np

import sar.camera as camera
from sar.camera import CameraSource, same_frame


class FakeCapture:
    """Delivers `live` noisy frames, then repeats the last one forever (a paused camera)."""

    def __init__(self, live: int):
        self.live = live
        self.n = 0
        self.rng = np.random.default_rng(0)
        self.last = None

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, *args):
        return 0.0

    def read(self):
        time.sleep(0.005)
        self.n += 1
        if self.n <= self.live:
            self.last = self.rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        return True, self.last.copy()

    def release(self):
        pass


def test_same_frame():
    a = np.zeros((48, 64, 3), np.uint8)
    b = a.copy()
    assert same_frame(a, b)
    b[8, 8, 0] = 1
    assert not same_frame(a, b)
    assert not same_frame(None, a)


def test_frozen_stream_stops_the_frame_clock(monkeypatch):
    monkeypatch.setattr(camera, "_open_capture", lambda source: FakeCapture(live=5))
    cam = CameraSource(0)
    try:
        time.sleep(0.3)  # 5 live frames, then about 55 repeats of the last one
        _, t = cam.read()
        assert cam.frame_count == 5
        assert time.monotonic() - t > 0.2  # the mission would now treat the camera as paused
    finally:
        cam.close()

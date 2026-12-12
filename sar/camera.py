"""Video source: webcam (Continuity Camera), network stream or video file.

cv2.VideoCapture buffers frames. If the control loop reads slower than the camera produces,
it ends up reacting to the past. A background thread therefore reads continuously and keeps
only the most recent frame; the loop always asks for that one.

When the Continuity Camera pauses, the macOS backend keeps handing out the last image again and
again. A real camera never produces two bit-identical frames (there is always sensor noise), so
a repeated frame does not count as new: its arrival time stays that of the last real frame, and
the mission sees the camera as paused.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np


def _open_capture(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, int):
        # On macOS the AVFoundation backend is the one that sees the Continuity Camera.
        backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
        return cv2.VideoCapture(source, backend)
    return cv2.VideoCapture(source)


def same_frame(a: np.ndarray | None, b: np.ndarray) -> bool:
    """True if `b` repeats `a` (compared on a sparse grid of pixels, which is enough and cheap)."""
    return a is not None and a.shape == b.shape and np.array_equal(a[::8, ::8], b[::8, ::8])


class CameraSource:
    """Reads frames in a thread and always exposes the latest one.

    Video files are played at their original frame rate, for realistic offline tests.
    """

    def __init__(self, source: int | str, width: int | None = None, height: int | None = None):
        self.source = source
        self.cap = _open_capture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera/stream: {source!r}")
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._is_file = isinstance(source, str) and Path(source).exists()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._file_period = 1.0 / fps if self._is_file and fps > 0 else 0.0

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._frame_count = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                if self._is_file:
                    self._running = False
                    break
                time.sleep(0.01)
                continue
            repeated = not self._is_file and same_frame(self._frame, frame)
            with self._lock:
                self._frame = frame
                if not repeated:
                    self._frame_time = time.monotonic()
                    self._frame_count += 1
            if self._file_period:
                time.sleep(self._file_period)

    def read(self, timeout: float = 10.0) -> tuple[np.ndarray, float]:
        """Return (frame, arrival time). Waits up to `timeout` for the first frame.

        The Continuity Camera can take several seconds to deliver its first frame while the
        iPhone wakes up and connects, so the default timeout is generous.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if self._frame is not None:
                    return self._frame.copy(), self._frame_time
            if time.monotonic() > deadline or not self._running:
                raise TimeoutError(
                    f"No frames from camera {self.source!r} after {timeout:.0f} s. "
                    "Check that it is the right index (try another one with --source) "
                    "and, for the Continuity Camera, that the iPhone is locked, still and near the Mac."
                )
            time.sleep(0.005)

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()

    def __enter__(self) -> "CameraSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def list_cameras(max_index: int = 5) -> list[int]:
    """Webcam indices that open. The Continuity Camera usually shows up as 0 or 1."""
    found = []
    for i in range(max_index):
        cap = _open_capture(i)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found

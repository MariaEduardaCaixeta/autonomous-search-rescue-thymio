"""Perception tests on synthetic images built with the same generator used for printing."""
import cv2
import numpy as np
import pytest

from sar.perception import Detector, parse_node_qr
from tools.make_markers import qr_image


def place(canvas: np.ndarray, img: np.ndarray, x: int, y: int, size: int) -> None:
    canvas[y:y + size, x:x + size] = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def scene(*items: tuple[np.ndarray, int, int, int]) -> np.ndarray:
    canvas = np.full((720, 1280), 255, np.uint8)
    for img, x, y, size in items:
        place(canvas, img, x, y, size)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector()


@pytest.mark.parametrize(
    "text,expected",
    [("I1:E", ("I1", "E")), (" A ", ("A", None)), ("B:s", ("B", "S")), ("", None), ("I1:X", None), (":N", None)],
)
def test_parse_node_qr(text, expected):
    assert parse_node_qr(text) == expected


def test_detects_multiple_qr_with_geometry(detector):
    frame = scene(
        (qr_image("A:N"), 60, 200, 300),     # left
        (qr_image("B:S"), 820, 150, 400),    # right, bigger
    )
    p = detector.detect(frame)
    left = next(n for n in p.nodes if n.node == "A")
    right = next(n for n in p.nodes if n.node == "B")
    assert left.offset_x < 0 < right.offset_x
    assert p.closest_node().node == "B"
    # The area grows with the square of the size (the generated image includes a white border).
    assert right.area / left.area == pytest.approx((400 / 300) ** 2, rel=0.1)


def test_reads_node_qr_with_heading(detector):
    frame = scene((qr_image("I1:E"), 500, 150, 400))
    p = detector.detect(frame)
    assert len(p.nodes) == 1
    assert (p.nodes[0].node, p.nodes[0].heading) == ("I1", "E")

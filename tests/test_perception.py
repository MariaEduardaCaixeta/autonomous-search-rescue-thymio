"""Perception tests on synthetic images built with the same generator used for printing."""
import cv2
import numpy as np
import pytest

from sar.perception import Detector, parse_node_qr
from tools.make_markers import aruco_image, qr_image


def place(canvas: np.ndarray, img: np.ndarray, x: int, y: int, size: int) -> None:
    canvas[y:y + size, x:x + size] = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def scene(*items: tuple[np.ndarray, int, int, int]) -> np.ndarray:
    canvas = np.full((720, 1280), 255, np.uint8)
    for img, x, y, size in items:
        place(canvas, img, x, y, size)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector(node_aruco_ids=(0, 49))


@pytest.mark.parametrize(
    "text,expected",
    [("I1:E", ("I1", "E")), (" A ", ("A", None)), ("B:s", ("B", "S")), ("", None), ("I1:X", None), (":N", None)],
)
def test_parse_node_qr(text, expected):
    assert parse_node_qr(text) == expected


def test_detects_multiple_victims_with_geometry(detector):
    frame = scene(
        (aruco_image(100, "DICT_4X4_250"), 100, 200, 200),   # left
        (aruco_image(105, "DICT_4X4_250"), 900, 200, 300),   # right, bigger
    )
    p = detector.detect(frame, qr=False)
    ids = sorted(v.victim_id for v in p.victims)
    assert ids == [100, 105]
    left = next(v for v in p.victims if v.victim_id == 100)
    right = next(v for v in p.victims if v.victim_id == 105)
    assert left.offset_x < 0 < right.offset_x
    assert p.closest_victim().victim_id == 105
    assert right.area == pytest.approx(300 * 300 / (1280 * 720), rel=0.1)


def test_aruco_outside_victim_range_is_not_a_victim(detector):
    frame = scene((aruco_image(7, "DICT_4X4_250"), 500, 200, 250))
    p = detector.detect(frame, qr=False)
    assert p.victims == []
    assert [n.node for n in p.nodes] == ["7"]  # plan B: node as ArUco


def test_reads_node_qr_with_heading(detector):
    frame = scene((qr_image("I1:E"), 500, 150, 400))
    p = detector.detect(frame)
    assert len(p.nodes) == 1
    assert (p.nodes[0].node, p.nodes[0].heading) == ("I1", "E")


def test_qr_and_victim_in_same_frame(detector):
    frame = scene(
        (qr_image("C:N"), 80, 150, 400),
        (aruco_image(110, "DICT_4X4_250"), 800, 200, 300),
    )
    p = detector.detect(frame)
    assert [(n.node, n.heading) for n in p.nodes] == [("C", "N")]
    assert [v.victim_id for v in p.victims] == [110]

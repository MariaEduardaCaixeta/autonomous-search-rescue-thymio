"""Doll detection tests on a real photo of the four figures standing on the arena cardboard.

The figures touch each other in the photo, so the detection tests paste each one, apart, onto
a cardboard background (as they will stand in the arena).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from sar.dolls import CardboardModel, DollDetector, DollGallery
from sar.perception import Detector

PHOTO = Path(__file__).parent / "data" / "dolls_on_cardboard.jpg"
# Boxes around each figure, in 640-px-wide coordinates of the photo.
BOXES_640 = {
    "red_suit": (40, 70, 125, 200),
    "silver_robot": (165, 90, 135, 182),
    "yellow_coat": (298, 75, 137, 193),
    "red_vest": (432, 90, 128, 172),
}
FLOOR_640 = (100, 300, 450, 160)


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    img = cv2.imread(str(PHOTO))
    assert img is not None
    return img


def _scaled(box, img):
    k = img.shape[1] / 640
    return tuple(int(v * k) for v in box)


@pytest.fixture(scope="module")
def gallery(photo) -> DollGallery:
    x, y, w, h = _scaled(FLOOR_640, photo)
    g = DollGallery(CardboardModel.from_sample(photo[y:y + h, x:x + w]))
    for name, box in BOXES_640.items():
        g.register(name, photo, _scaled(box, photo))
    return g


def _scene(photo, gallery, scale, order):
    x, y, w, h = _scaled(FLOOR_640, photo)
    scene = cv2.resize(photo[y:y + h, x:x + w], (1280, 720))
    for i, name in enumerate(order):
        bx, by, bw, bh = _scaled(BOXES_640[name], photo)
        crop = cv2.resize(photo[by:by + bh, bx:bx + bw], None, fx=scale, fy=scale)
        mask = gallery.cardboard.foreground(crop) > 0
        ch, cw = crop.shape[:2]
        region = scene[150:150 + ch, 40 + i * 310:40 + i * 310 + cw]
        region[mask] = crop[mask]
    return scene


@pytest.mark.parametrize("scale", [0.9, 0.55])
@pytest.mark.parametrize("order", [
    ["red_suit", "silver_robot", "yellow_coat", "red_vest"],
    ["red_vest", "yellow_coat", "red_suit", "silver_robot"],
])
def test_identifies_every_doll_when_apart(photo, gallery, scale, order):
    scene = _scene(photo, gallery, scale, order)
    matches = DollDetector(gallery).detect(scene)
    found = sorted(matches, key=lambda m: m.box[0])
    assert [m.name for m in found] == order


def test_empty_cardboard_has_no_victims(photo, gallery):
    x, y, w, h = _scaled(FLOOR_640, photo)
    empty = cv2.resize(photo[y:y + h, x:x + w], (1280, 720))
    assert DollDetector(gallery).detect(empty) == []


def test_the_two_red_dolls_are_distinct(gallery):
    hist = {d.name: d.histogram for d in gallery.dolls}
    d = cv2.compareHist(hist["red_suit"], hist["red_vest"], cv2.HISTCMP_BHATTACHARYYA)
    assert d > 0.4


def test_gallery_round_trip(tmp_path, gallery):
    path = tmp_path / "gallery.npz"
    gallery.save(path)
    loaded = DollGallery.load(path)
    assert [d.name for d in loaded.dolls] == [d.name for d in gallery.dolls]
    assert np.allclose(loaded.dolls[0].histogram, gallery.dolls[0].histogram)


def test_detector_reports_dolls_as_victims(photo, gallery):
    scene = _scene(photo, gallery, 0.7, list(BOXES_640))
    p = Detector(doll_detector=DollDetector(gallery)).detect(scene, qr=False)
    assert sorted(v.name for v in p.victims) == sorted(BOXES_640)
    assert all(-1 <= v.offset_x <= 1 and v.area > 0 for v in p.victims)

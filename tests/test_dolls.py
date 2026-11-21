"""Doll detection tests on a real photo of the four figures standing on the arena cardboard."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from sar.dolls import DollDetector, DollGallery, segment_in_box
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


def _scaled(box, img):
    k = img.shape[1] / 640
    return tuple(int(v * k) for v in box)


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    img = cv2.imread(str(PHOTO))
    assert img is not None
    return img


@pytest.fixture(scope="module")
def gallery(photo) -> DollGallery:
    g = DollGallery()
    boxes = [_scaled(b, photo) for b in BOXES_640.values()]
    for name, box in zip(BOXES_640, boxes):
        # All four dolls share the photo, so learn the background separately, without them.
        g.register(name, photo, box, learn_background=False)
    g.add_background(photo, exclude=boxes)
    return g


@pytest.fixture(scope="module")
def detector(gallery) -> DollDetector:
    return DollDetector(gallery)


def _scene(photo, scale, order):
    """Paste each doll (cut out with GrabCut) apart on a cardboard background."""
    x, y, w, h = _scaled(FLOOR_640, photo)
    scene = cv2.resize(photo[y:y + h, x:x + w], (1280, 720))
    for i, name in enumerate(order):
        bx, by, bw, bh = _scaled(BOXES_640[name], photo)
        pad = 10
        crop = photo[by - pad:by + bh + pad, bx - pad:bx + bw + pad]
        mask = segment_in_box(crop, (pad, pad, bw, bh)) > 0
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        mask = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
        ch, cw = crop.shape[:2]
        region = scene[100:100 + ch, 40 + i * 310:40 + i * 310 + cw]
        region[mask] = crop[mask]
    return scene


@pytest.mark.parametrize("scale", [0.9, 0.55])
@pytest.mark.parametrize("order", [
    ["red_suit", "silver_robot", "yellow_coat", "red_vest"],
    ["red_vest", "yellow_coat", "red_suit", "silver_robot"],
])
def test_identifies_every_doll_when_apart(photo, detector, scale, order):
    matches = detector.detect(_scene(photo, scale, order))
    assert [m.name for m in sorted(matches, key=lambda m: m.box[0])] == order


def test_identifies_every_doll_even_when_touching(photo, detector):
    # In the original photo the figures stand shoulder to shoulder.
    matches = detector.detect(photo)
    assert [m.name for m in sorted(matches, key=lambda m: m.box[0])] == list(BOXES_640)


def test_empty_cardboard_has_no_victims(photo, detector):
    x, y, w, h = _scaled(FLOOR_640, photo)
    assert detector.detect(cv2.resize(photo[y:y + h, x:x + w], (1280, 720))) == []
    # Upper strip: wall cardboard, a darker fold and the corrugated edge, no dolls.
    assert detector.detect(photo[: int(photo.shape[0] * 0.12)]) == []


def test_registration_separates_doll_from_cardboard(photo):
    g = DollGallery()
    _, fill = g.register("red_suit", photo, _scaled(BOXES_640["red_suit"], photo))
    assert 0.3 < fill < 0.8
    assert g.background.sum() > 0


def test_gallery_round_trip(tmp_path, gallery):
    path = tmp_path / "gallery.npz"
    gallery.save(path)
    loaded = DollGallery.load(path)
    assert [d.name for d in loaded.dolls] == [d.name for d in gallery.dolls]
    assert np.allclose(loaded.background, gallery.background)


def test_old_gallery_format_is_rejected(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, names=np.array(["x"]))
    with pytest.raises(ValueError, match="older version"):
        DollGallery.load(path)


def test_detector_reports_dolls_as_victims(photo, detector):
    p = Detector(doll_detector=detector).detect(_scene(photo, 0.7, list(BOXES_640)), qr=False)
    assert sorted(v.name for v in p.victims) == sorted(BOXES_640)
    assert all(-1 <= v.offset_x <= 1 and v.area > 0 for v in p.victims)

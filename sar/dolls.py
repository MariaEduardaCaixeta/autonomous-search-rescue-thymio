"""Victim detection for toy figures (dolls), without any trained model.

The arena is built from a single kind of cardboard, so detection works in two steps:

1. Foreground: every pixel whose colour departs from the cardboard is a candidate. Chroma (the
   a/b channels of Lab) catches coloured parts and the bluish grey of metallic paint; a low
   lightness threshold catches black parts. Doll faces often share the cardboard colour and are
   missed, which is fine: the body is enough.
2. Identity: each connected blob is described by an HSV colour histogram and compared with the
   registered dolls (Bhattacharyya distance). The closest doll under a threshold wins.

Requirements for this to hold: dolls stand apart from each other (touching dolls merge into one
blob), walls and floor are the same cardboard, and lighting is even.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HIST_BINS = (18, 8, 8)  # H, S, V
HIST_RANGES = [0, 180, 0, 256, 0, 256]
WORK_WIDTH = 640  # frames are downscaled to this width for segmentation


@dataclass
class CardboardModel:
    """Mean Lab colour of the arena cardboard and the thresholds that separate dolls from it."""

    lab_mean: np.ndarray  # (3,) float32, OpenCV 8-bit Lab scale
    chroma_threshold: float = 10.0  # a/b distance above which a pixel is not cardboard
    dark_ratio: float = 0.55  # L below dark_ratio * cardboard L is not cardboard (black parts)

    @classmethod
    def from_sample(cls, bgr_pixels: np.ndarray, **kwargs) -> "CardboardModel":
        lab = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return cls(lab.astype(np.float32).mean(axis=0), **kwargs)

    def foreground(self, bgr: np.ndarray) -> np.ndarray:
        """uint8 mask (255 = not cardboard), cleaned with morphology."""
        blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - self.lab_mean[1], lab[..., 2] - self.lab_mean[2])
        mask = (chroma > self.chroma_threshold) | (lab[..., 0] < self.dark_ratio * self.lab_mean[0])
        mask = mask.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def colour_histogram(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(HIST_BINS), HIST_RANGES)
    total = float(hist.sum())
    return (hist / total if total > 0 else hist).astype(np.float32)


@dataclass
class Doll:
    name: str
    histogram: np.ndarray
    samples: int = 1

    def add_sample(self, histogram: np.ndarray) -> None:
        """Running average over every registration view of this doll."""
        self.histogram = (self.histogram * self.samples + histogram) / (self.samples + 1)
        self.samples += 1


@dataclass
class DollGallery:
    cardboard: CardboardModel
    dolls: list[Doll] = field(default_factory=list)

    def register(self, name: str, frame: np.ndarray, box: tuple[int, int, int, int]) -> Doll:
        """Add one view of a doll: `box` (x, y, w, h in frame pixels) surrounds it on cardboard.

        The frame is processed at the same working size as during detection, so the
        foreground mask behaves the same way.
        """
        scale = WORK_WIDTH / frame.shape[1]
        small = _to_work_size(frame)
        x, y, w, h = (int(round(v * scale)) for v in box)
        crop = small[y:y + h, x:x + w]
        mask = self.cardboard.foreground(crop)
        if cv2.countNonZero(mask) == 0:
            raise ValueError(f"Nothing but cardboard inside the box for {name!r}")
        hist = colour_histogram(crop, mask)
        for doll in self.dolls:
            if doll.name == name:
                doll.add_sample(hist)
                return doll
        doll = Doll(name, hist)
        self.dolls.append(doll)
        return doll

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            cardboard_lab=self.cardboard.lab_mean,
            chroma_threshold=self.cardboard.chroma_threshold,
            dark_ratio=self.cardboard.dark_ratio,
            names=np.array([d.name for d in self.dolls]),
            samples=np.array([d.samples for d in self.dolls]),
            histograms=np.stack([d.histogram for d in self.dolls]) if self.dolls else np.zeros((0, *HIST_BINS)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DollGallery":
        data = np.load(path)
        cardboard = CardboardModel(
            data["cardboard_lab"].astype(np.float32),
            float(data["chroma_threshold"]),
            float(data["dark_ratio"]),
        )
        dolls = [
            Doll(str(n), h.astype(np.float32), int(s))
            for n, h, s in zip(data["names"], data["histograms"], data["samples"])
        ]
        return cls(cardboard, dolls)


@dataclass
class DollMatch:
    doll_index: int
    name: str
    distance: float
    box: tuple[int, int, int, int]  # x, y, w, h in original frame pixels
    accepted: bool = True  # False only in debug output: best match was too far


def _to_work_size(bgr: np.ndarray, width: int = WORK_WIDTH) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w == width:
        return bgr
    return cv2.resize(bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


class DollDetector:
    def __init__(self, gallery: DollGallery, max_distance: float = 0.6, min_area: float = 0.003):
        self.gallery = gallery
        self.max_distance = max_distance
        self.min_area = min_area  # minimum blob area as a fraction of the frame

    def detect(
        self,
        bgr: np.ndarray,
        ignore_boxes: list[tuple[int, int, int, int]] | None = None,
        debug: list[DollMatch] | None = None,
    ) -> list[DollMatch]:
        """Find registered dolls. `ignore_boxes` (x, y, w, h in frame pixels) are masked out,
        e.g. QR codes, whose white paper would otherwise show up as foreground.

        If `debug` is a list, every blob above a quarter of `min_area` is appended to it with its
        closest doll and distance, including the rejected ones (accepted=False).
        """
        if not self.gallery.dolls:
            return []
        scale = WORK_WIDTH / bgr.shape[1]
        small = _to_work_size(bgr)
        mask = self.gallery.cardboard.foreground(small)
        for x, y, w, h in ignore_boxes or []:
            x0, y0 = int(x * scale), int(y * scale)
            mask[max(0, y0):y0 + int(h * scale) + 1, max(0, x0):x0 + int(w * scale) + 1] = 0

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        min_px = self.min_area * mask.shape[0] * mask.shape[1]
        candidates: list[DollMatch] = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < (min_px / 4 if debug is not None else min_px):
                continue
            blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
            hist = colour_histogram(small[y:y + h, x:x + w], blob)
            distances = [
                cv2.compareHist(hist, d.histogram, cv2.HISTCMP_BHATTACHARYYA) for d in self.gallery.dolls
            ]
            best = int(np.argmin(distances))
            box = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
            ok = distances[best] <= self.max_distance and area >= min_px
            match = DollMatch(best, self.gallery.dolls[best].name, float(distances[best]), box, ok)
            if debug is not None:
                debug.append(match)
            if ok:
                candidates.append(match)

        # A doll is unique: if several blobs match the same doll, keep the closest match.
        best_per_doll: dict[int, DollMatch] = {}
        for c in candidates:
            if c.doll_index not in best_per_doll or c.distance < best_per_doll[c.doll_index].distance:
                best_per_doll[c.doll_index] = c
        return sorted(best_per_doll.values(), key=lambda m: m.doll_index)

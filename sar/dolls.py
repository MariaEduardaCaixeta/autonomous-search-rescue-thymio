"""Victim detection for toy figures (dolls), without any trained model.

Each doll and the arena background are described by colour histograms (HSV). For every pixel we
ask: "is this colour more typical of doll X or of the background?" That is a per-pixel Bayes
classifier built from histograms (histogram back-projection with a ratio histogram):

    P(doll | colour) = H_doll(colour) / (H_doll(colour) + H_background(colour))

1. Registration: the user draws a box around the doll. GrabCut separates the doll from what is
   around it inside the box, and the doll pixels build its histogram. Every pixel outside the box
   is background and feeds the background histogram (so walls, shadows and floor are all learned).
2. Detection: for each doll, back-project its ratio histogram, threshold, clean with morphology,
   and take the connected blobs. Each blob is then checked by comparing its own histogram with
   the doll's (Bhattacharyya distance). If two dolls claim the same region, the closer match wins.

Because each doll has its own map, two dolls standing close can still be told apart if their
colours differ. Colours shared with the cardboard (faces, a beige coat) count little; the parts
that are unique to the doll carry the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

FORMAT_VERSION = 2
HIST_BINS = (30, 16, 8)  # H, S, V
HIST_RANGES = [0, 180, 0, 256, 0, 256]
WORK_WIDTH = 640  # frames are downscaled to this width before processing


def _to_work_size(bgr: np.ndarray, width: int = WORK_WIDTH) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w == width:
        return bgr
    return cv2.resize(bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _raw_histogram(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.calcHist([hsv], [0, 1, 2], mask, list(HIST_BINS), HIST_RANGES).astype(np.float32)


def _normalised(hist: np.ndarray) -> np.ndarray:
    total = float(hist.sum())
    return hist / total if total > 0 else hist


def colour_histogram(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """HSV histogram that sums to 1, so it does not depend on how big the doll looks."""
    return _normalised(_raw_histogram(bgr, mask))


def segment_in_box(small: np.ndarray, box: tuple[int, int, int, int], iterations: int = 5) -> np.ndarray:
    """GrabCut inside `box` (working-size pixels): uint8 mask of the frame, 255 = object."""
    x, y, w, h = box
    mask = np.zeros(small.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, (x, y, w, h), bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


@dataclass
class Doll:
    name: str
    histogram: np.ndarray  # normalised
    samples: int = 1

    def add_sample(self, histogram: np.ndarray) -> None:
        """Running average over every registered view of this doll."""
        self.histogram = (self.histogram * self.samples + histogram) / (self.samples + 1)
        self.samples += 1


@dataclass
class DollGallery:
    background: np.ndarray = field(default_factory=lambda: np.zeros(HIST_BINS, np.float32))  # raw counts
    dolls: list[Doll] = field(default_factory=list)

    def add_background(self, frame: np.ndarray, exclude: list[tuple[int, int, int, int]] | None = None) -> None:
        """Learn background colours from a frame, ignoring the given boxes (frame pixels)."""
        small = _to_work_size(frame)
        mask = np.full(small.shape[:2], 255, np.uint8)
        s = small.shape[1] / frame.shape[1]
        for box in exclude or []:
            x, y, w, h = (int(round(v * s)) for v in box)
            mask[max(0, y):y + h, max(0, x):x + w] = 0
        self.background += _raw_histogram(small, mask)

    def register(
        self, name: str, frame: np.ndarray, box: tuple[int, int, int, int], learn_background: bool = True
    ) -> tuple[Doll, float]:
        """Add one view of a doll. `box` (x, y, w, h in frame pixels) surrounds it.

        With `learn_background`, everything outside the box feeds the background histogram, so
        the doll must be the only doll in view.

        Returns the doll and the fraction of the box that GrabCut kept as doll (a sanity check:
        a doll usually fills 30-70% of a tight box).
        """
        s = WORK_WIDTH / frame.shape[1]
        small = _to_work_size(frame)
        x, y, w, h = (int(round(v * s)) for v in box)
        x, y = max(0, x), max(0, y)
        w, h = min(w, small.shape[1] - x), min(h, small.shape[0] - y)
        if w < 8 or h < 8:
            raise ValueError("Box too small")
        mask = segment_in_box(small, (x, y, w, h))
        fill = cv2.countNonZero(mask) / float(w * h)
        if fill < 0.05:
            raise ValueError(f"Could not separate {name!r} from the background in that box")
        hist = colour_histogram(small, mask)
        if learn_background:
            self.add_background(frame, exclude=[box])

        for doll in self.dolls:
            if doll.name == name:
                doll.add_sample(hist)
                return doll, fill
        doll = Doll(name, hist)
        self.dolls.append(doll)
        return doll, fill

    def background_histogram(self) -> np.ndarray:
        return _normalised(self.background)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            version=FORMAT_VERSION,
            background=self.background,
            names=np.array([d.name for d in self.dolls]),
            samples=np.array([d.samples for d in self.dolls]),
            histograms=np.stack([d.histogram for d in self.dolls]) if self.dolls else np.zeros((0, *HIST_BINS)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DollGallery":
        data = np.load(path)
        if "version" not in data or int(data["version"]) != FORMAT_VERSION:
            raise ValueError(
                f"{path} was made by an older version of the detector. Delete it and register the dolls again."
            )
        dolls = [
            Doll(str(n), h.astype(np.float32), int(s))
            for n, h, s in zip(data["names"], data["histograms"], data["samples"])
        ]
        return cls(data["background"].astype(np.float32), dolls)


@dataclass
class DollMatch:
    doll_index: int
    name: str
    distance: float
    box: tuple[int, int, int, int]  # x, y, w, h in original frame pixels
    accepted: bool = True  # False only in debug output
    reason: str = ""  # why it was rejected: "far", "small", "overlap"


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


def _near(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: float = 1.0) -> bool:
    """True if box b touches box a grown by `margin` of its size on every side."""
    ax, ay, aw, ah = a
    gx, gy = ax - margin * aw, ay - margin * ah
    gw, gh = aw * (1 + 2 * margin), ah * (1 + 2 * margin)
    bx, by, bw, bh = b
    return bx < gx + gw and bx + bw > gx and by < gy + gh and by + bh > gy


class DollDetector:
    def __init__(
        self,
        gallery: DollGallery,
        max_distance: float = 0.7,
        min_area: float = 0.003,
        probability: float = 0.6,
    ):
        self.gallery = gallery
        self.max_distance = max_distance
        self.min_area = min_area  # minimum blob area as a fraction of the frame
        self.probability = probability  # P(doll | colour) above which a pixel belongs to the doll
        bg = gallery.background_histogram()
        bg_weight = max(len(gallery.dolls), 1)  # prior: background is more common than any doll
        all_dolls = sum((d.histogram for d in gallery.dolls), np.zeros(HIST_BINS, np.float32))
        self._ratio = []
        self._reference = []
        for d in gallery.dolls:
            # Competing hypotheses: the background and every OTHER doll. Colours shared by all
            # dolls (skin, black eyes) score low; colours unique to this doll score high.
            others = all_dolls - d.histogram
            ratio = d.histogram / (d.histogram + others + bg_weight * bg + 1e-9)
            self._ratio.append((ratio * 255).astype(np.float32))
            # Reference for the verification step: the doll's histogram restricted to the colours
            # that the probability map keeps, i.e. what a detected blob can actually contain.
            self._reference.append(_normalised(d.histogram * (ratio >= probability)))

    @staticmethod
    def bin_indices(small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Histogram bin of every pixel (same binning as calcHist with HIST_BINS/HIST_RANGES)."""
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.int32)
        return (
            hsv[..., 0] * HIST_BINS[0] // 180,
            hsv[..., 1] * HIST_BINS[1] // 256,
            hsv[..., 2] * HIST_BINS[2] // 256,
        )

    def probability_map(self, small: np.ndarray, doll_index: int, bins=None) -> np.ndarray:
        """uint8 map of P(doll | colour) * 255 (manual back-projection with the ratio histogram)."""
        ih, is_, iv = bins if bins is not None else self.bin_indices(small)
        prob = self._ratio[doll_index][ih, is_, iv].astype(np.uint8)
        return cv2.GaussianBlur(prob, (7, 7), 0)

    def detect(
        self,
        bgr: np.ndarray,
        ignore_boxes: list[tuple[int, int, int, int]] | None = None,
        debug: list[DollMatch] | None = None,
    ) -> list[DollMatch]:
        """Find registered dolls. `ignore_boxes` (x, y, w, h in frame pixels) are masked out,
        e.g. QR codes. If `debug` is a list, rejected candidates are appended to it too."""
        if not self.gallery.dolls:
            return []
        scale = WORK_WIDTH / bgr.shape[1]
        small = _to_work_size(bgr)
        ignore = np.zeros(small.shape[:2], np.uint8)
        for x, y, w, h in ignore_boxes or []:
            x0, y0 = int(x * scale), int(y * scale)
            ignore[max(0, y0):y0 + int(h * scale) + 1, max(0, x0):x0 + int(w * scale) + 1] = 255

        min_px = self.min_area * small.shape[0] * small.shape[1]
        threshold = int(self.probability * 255)
        open_k = np.ones((3, 3), np.uint8)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        candidates: list[DollMatch] = []

        bins = self.bin_indices(small)
        for i, doll in enumerate(self.gallery.dolls):
            prob = self.probability_map(small, i, bins)
            mask = np.where((prob >= threshold) & (ignore == 0), 255, 0).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for j in range(1, n):
                x, y, w, h, area = stats[j]
                if area < min_px / 4:
                    continue
                blob = (labels[y:y + h, x:x + w] == j).astype(np.uint8) * 255
                dist = cv2.compareHist(colour_histogram(small[y:y + h, x:x + w], blob), self._reference[i],
                                       cv2.HISTCMP_BHATTACHARYYA)
                box = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                reason = "small" if area < min_px else ("far" if dist > self.max_distance else "")
                candidates.append(DollMatch(i, doll.name, float(dist), box, not reason, reason))

        # Keep the best blob per doll, then let the closer match win where two dolls overlap.
        best: dict[int, DollMatch] = {}
        for c in candidates:
            if c.accepted and (c.doll_index not in best or c.distance < best[c.doll_index].distance):
                best[c.doll_index] = c
        best_ids = {id(c) for c in best.values()}
        for c in candidates:
            if c.accepted and id(c) not in best_ids:
                c.accepted, c.reason = False, "duplicate"
        # A doll often splits into several blobs (e.g. coat and hair, with a cardboard-coloured
        # face in between). Grow each best box with nearby blobs of the same doll.
        # Only blobs whose colours also match the doll are merged: a "far" blob (wall or floor that
        # passed the pixel threshold) would otherwise blow the box up to most of the frame.
        for c in best.values():
            for o in candidates:
                if (o is not c and o.doll_index == c.doll_index and o.reason in ("", "duplicate")
                        and _near(c.box, o.box)):
                    c.box = _union(c.box, o.box)

        kept: list[DollMatch] = []
        for c in sorted(best.values(), key=lambda m: m.distance):
            if any(_iou(c.box, k.box) > 0.3 for k in kept):
                c.accepted, c.reason = False, "overlap"
            else:
                kept.append(c)

        if debug is not None:
            kept_ids = {id(k) for k in kept}
            debug.extend(c for c in candidates if id(c) not in kept_ids)
            debug.extend(kept)
        return sorted(kept, key=lambda m: m.doll_index)

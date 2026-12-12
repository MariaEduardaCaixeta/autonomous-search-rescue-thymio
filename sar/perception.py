"""Detection of nodes (QR codes) and victims (registered toy figures).

No trained model: QRCodeDetector reads the QR content and victims are registered dolls
(see sar/dolls.py). For the approach, the position in the image is enough: the
horizontal offset tells which way to turn and the area tells whether the robot is close.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .dolls import DollDetector, DollGallery

HEADINGS = ("N", "E", "S", "W")


@dataclass
class Marker:
    """Something detected in the image, with geometry normalised by the frame size."""

    corners: np.ndarray  # (4, 2) in pixels
    frame_shape: tuple[int, int]  # (height, width)

    @property
    def center(self) -> tuple[float, float]:
        c = self.corners.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def offset_x(self) -> float:
        """-1 (left edge) to 1 (right edge); 0 = centred."""
        w = self.frame_shape[1]
        return (self.center[0] - w / 2) / (w / 2)

    @property
    def area(self) -> float:
        """Fraction of the image covered by the marker (0 to 1)."""
        h, w = self.frame_shape
        return float(cv2.contourArea(self.corners.astype(np.float32))) / (h * w)


@dataclass
class NodeSighting(Marker):
    node: str = ""
    heading: str | None = None  # direction the robot faces, read from QR "NODE:HEADING"
    raw: str = ""


@dataclass
class VictimSighting(Marker):
    victim_id: int = -1  # the doll's index in the gallery
    name: str = ""


def _box_corners(x: int, y: int, w: int, h: int) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


@dataclass
class Perception:
    nodes: list[NodeSighting] = field(default_factory=list)
    victims: list[VictimSighting] = field(default_factory=list)

    def closest_victim(self) -> VictimSighting | None:
        return max(self.victims, key=lambda v: v.area, default=None)

    def closest_node(self) -> NodeSighting | None:
        return max(self.nodes, key=lambda n: n.area, default=None)


def parse_node_qr(text: str) -> tuple[str, str | None] | None:
    """'I1:E' -> ('I1', 'E'); 'A' -> ('A', None); empty or invalid text -> None."""
    text = text.strip()
    if not text:
        return None
    node, sep, heading = text.partition(":")
    node = node.strip()
    if not node:
        return None
    heading = heading.strip().upper() if sep else None
    if heading is not None and heading not in HEADINGS:
        return None
    return node, heading


class Detector:
    def __init__(self, doll_detector: DollDetector | None = None):
        self._qr = cv2.QRCodeDetector()
        # Without a doll detector only the node QR codes are detected (used by some tests).
        self.doll_detector = doll_detector

    @classmethod
    def from_config(cls, cfg: dict) -> "Detector":
        from .config import resolve

        p = cfg["perception"]
        gallery_path = resolve(p["dolls"]["gallery"])
        if not gallery_path.exists():
            raise FileNotFoundError(
                f"No doll gallery at {gallery_path}. Register the dolls first: "
                "python -m tools.register_dolls"
            )
        doll_detector = DollDetector(
            DollGallery.load(gallery_path),
            max_distance=p["dolls"].get("max_distance", 0.7),
            min_area=p["dolls"].get("min_area", 0.003),
            probability=p["dolls"].get("probability", 0.6),
        )
        return cls(doll_detector=doll_detector)

    def detect(self, frame: np.ndarray, qr: bool = True) -> Perception:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        shape = gray.shape[:2]
        result = Perception()

        if qr:
            result.nodes.extend(self._detect_qr(gray, shape))

        if self.doll_detector is not None and frame.ndim == 3:
            # Mask out the node QR codes so their paper is never taken for part of a doll.
            ignore = [tuple(cv2.boundingRect(n.corners.astype(np.float32))) for n in result.nodes]
            for m in self.doll_detector.detect(frame, ignore_boxes=ignore):
                result.victims.append(
                    VictimSighting(_box_corners(*m.box), shape, victim_id=m.doll_index, name=m.name)
                )
        return result

    def _detect_qr(self, gray: np.ndarray, shape: tuple[int, int]) -> list[NodeSighting]:
        ok, texts, points, _ = self._qr.detectAndDecodeMulti(gray)
        if not ok or points is None:
            return []
        found = []
        for text, pts in zip(texts, points):
            parsed = parse_node_qr(text)
            if parsed is None:
                continue  # QR located but not decoded (blur, distance) or unexpected content
            node, heading = parsed
            found.append(NodeSighting(pts.reshape(4, 2), shape, node=node, heading=heading, raw=text))
        return found


def draw(frame: np.ndarray, perception: Perception) -> np.ndarray:
    """Draw detections on top of the frame (for the M1 demo)."""
    out = frame.copy()
    for n in perception.nodes:
        pts = n.corners.astype(int)
        cv2.polylines(out, [pts], True, (255, 160, 0), 3)
        label = f"NODE {n.node} a={n.area:.3f}" + (f" facing {n.heading}" if n.heading else "")
        cv2.putText(out, label, tuple(int(p) for p in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 160, 0), 2)
    for v in perception.victims:
        pts = v.corners.astype(int)
        cv2.polylines(out, [pts], True, (0, 0, 255), 3)
        label = f"VICTIM {v.name or v.victim_id} dx={v.offset_x:+.2f} a={v.area:.3f}"
        cv2.putText(out, label, tuple(int(p) for p in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    h, w = out.shape[:2]
    cv2.line(out, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)
    return out

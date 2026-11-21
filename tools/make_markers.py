"""Generate printable PNGs for the node QR codes and the victim ArUco markers.

For every node, one QR code per incoming corridor is generated, containing "NODE:HEADING",
where HEADING is the direction the robot faces when it arrives through that corridor.
Stick each one on the wall the robot faces when arriving from that corridor.

Usage:
    python -m tools.make_markers --victims 6
    python -m tools.make_markers --map maps/arena.yaml --out markers_out --victims 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from sar.config import load_config, resolve
from sar.world_map import OPPOSITE, WorldMap

MARKER_PX = 800  # marker side in pixels; print each file at the same physical size
MARGIN_PX = 80
LABEL_PX = 90


def node_qr_texts(world: WorldMap) -> list[str]:
    texts = []
    for name, node in world.nodes.items():
        for direction in sorted(node.exits):
            # The neighbour lies in `direction`, so a robot arriving from it faces the opposite way.
            texts.append(f"{name}:{OPPOSITE[direction]}")
    return texts


def qr_image(text: str) -> np.ndarray:
    small = cv2.QRCodeEncoder.create().encode(text)
    return cv2.resize(small, (MARKER_PX, MARKER_PX), interpolation=cv2.INTER_NEAREST)


def aruco_image(marker_id: int, dictionary_name: str) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    return cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_PX)


def with_label(img: np.ndarray, label: str) -> np.ndarray:
    """Add a white margin (needed for detection) and a caption below the marker."""
    h, w = img.shape[:2]
    canvas = np.full((h + 2 * MARGIN_PX + LABEL_PX, w + 2 * MARGIN_PX), 255, np.uint8)
    canvas[MARGIN_PX:MARGIN_PX + h, MARGIN_PX:MARGIN_PX + w] = img
    cv2.putText(canvas, label, (MARGIN_PX, h + 2 * MARGIN_PX + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    return canvas


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default=cfg["map"])
    parser.add_argument("--out", default="markers_out")
    parser.add_argument("--victims", type=int, default=6, help="number of victim markers")
    args = parser.parse_args()

    out = resolve(args.out)
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "victims").mkdir(parents=True, exist_ok=True)

    world = WorldMap.load(resolve(args.map))
    for text in node_qr_texts(world):
        path = out / "nodes" / f"node_{text.replace(':', '_')}.png"
        cv2.imwrite(str(path), with_label(qr_image(text), f"node {text}"))

    p = cfg["perception"]
    first_id, last_id = p["victim_ids"]
    ids = list(range(first_id, min(first_id + args.victims, last_id + 1)))
    for i in ids:
        path = out / "victims" / f"victim_{i}.png"
        cv2.imwrite(str(path), with_label(aruco_image(i, p["aruco_dictionary"]), f"victim {i}"))

    print(f"{len(node_qr_texts(world))} node QR codes and {len(ids)} victim markers written to {out}")


if __name__ == "__main__":
    main()

"""Generate printable PNGs for the node QR codes and the victim ArUco markers.

For every node, one QR code per incoming corridor is generated, containing "NODE:HEADING",
where HEADING is the direction the robot faces when it arrives through that corridor.
Stick each one on the wall the robot faces when arriving from that corridor.

Besides one PNG per marker, an A4 PDF (markers.pdf) is written with every marker at the same
physical size, a cut line around each one and a 5 cm scale bar to check the print scale.
Print it at 100% / "actual size", never "fit to page".

Usage:
    python -m tools.make_markers --victims 6
    python -m tools.make_markers --map maps/arena.yaml --out markers_out --victims 4 --size-cm 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


DPI = 300
A4_CM = (21.0, 29.7)
COLS, ROWS = 2, 2


def _cm(v: float) -> int:
    return round(v / 2.54 * DPI)


def _font(size_px: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size_px)


def write_pdf(items: list[tuple[np.ndarray, str, str]], path: Path, size_cm: float) -> int:
    """Lay out (marker image, title, hint) items on A4 pages, COLS x ROWS per page.

    Each marker keeps a white quiet zone of 1/6 of its size (needed for detection) inside a
    dashed cut line. Returns the number of pages.
    """
    page_w, page_h = _cm(A4_CM[0]), _cm(A4_CM[1])
    marker = _cm(size_cm)
    quiet = marker // 6
    cell_w = marker + 2 * quiet
    label_h = _cm(1.2)
    cell_h = cell_w + label_h
    gap_x = (page_w - COLS * cell_w) // (COLS + 1)
    gap_y = (page_h - _cm(1.5) - ROWS * cell_h) // (ROWS + 1)
    if gap_x < 0 or gap_y < 0:
        raise ValueError(f"{size_cm} cm markers do not fit {COLS}x{ROWS} on A4; use a smaller --size-cm")

    title_font, hint_font, small_font = _font(_cm(0.45)), _font(_cm(0.3)), _font(_cm(0.3))
    per_page = COLS * ROWS
    pages = []
    for start in range(0, len(items), per_page):
        page = Image.new("L", (page_w, page_h), 255)
        draw = ImageDraw.Draw(page)
        for k, (img, title, hint) in enumerate(items[start:start + per_page]):
            col, row = k % COLS, k // COLS
            x = gap_x + col * (cell_w + gap_x)
            y = gap_y + row * (cell_h + gap_y)
            tile = cv2.resize(img, (marker, marker), interpolation=cv2.INTER_NEAREST)
            page.paste(Image.fromarray(tile), (x + quiet, y + quiet))
            _dashed_rect(draw, x, y, x + cell_w, y + cell_h)
            draw.text((x + quiet, y + cell_w), title, fill=0, font=title_font)
            draw.text((x + quiet, y + cell_w + _cm(0.55)), hint, fill=90, font=hint_font)
        # Scale bar to check the printer did not resize the page.
        bar_y = page_h - _cm(1.0)
        draw.rectangle((_cm(1.5), bar_y, _cm(6.5), bar_y + _cm(0.15)), fill=0)
        draw.text((_cm(6.8), bar_y - _cm(0.12)),
                  f"5 cm (check after printing) - markers {size_cm:g} cm - page {len(pages) + 1}",
                  fill=0, font=small_font)
        pages.append(page)

    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=DPI)
    return len(pages)


def _dashed_rect(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, dash: int = 30) -> None:
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        length = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for t in range(0, length, 2 * dash):
            t2 = min(t + dash, length)
            p = (a[0] + (b[0] - a[0]) * t // length, a[1] + (b[1] - a[1]) * t // length)
            q = (a[0] + (b[0] - a[0]) * t2 // length, a[1] + (b[1] - a[1]) * t2 // length)
            draw.line((p, q), fill=170, width=3)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default=cfg["map"])
    parser.add_argument("--out", default="markers_out")
    default_victims = 0 if cfg["perception"].get("victims") == "dolls" else 6
    parser.add_argument("--victims", type=int, default=default_victims,
                        help="number of ArUco victim markers (default 0 when victims are dolls)")
    parser.add_argument("--size-cm", type=float, default=7.5, help="printed marker side in cm")
    args = parser.parse_args()

    out = resolve(args.out)
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "victims").mkdir(parents=True, exist_ok=True)

    world = WorldMap.load(resolve(args.map))
    pdf_items: list[tuple[np.ndarray, str, str]] = []
    for text in node_qr_texts(world):
        path = out / "nodes" / f"node_{text.replace(':', '_')}.png"
        img = qr_image(text)
        cv2.imwrite(str(path), with_label(img, f"node {text}"))
        node, heading = text.split(":")
        pdf_items.append((img, f"Node {node}  ({text})",
                          f"At {node}, on the wall seen when arriving heading {heading}"))

    p = cfg["perception"]
    first_id, last_id = p["victim_ids"]
    ids = list(range(first_id, min(first_id + args.victims, last_id + 1)))
    for i in ids:
        path = out / "victims" / f"victim_{i}.png"
        img = aruco_image(i, p["aruco_dictionary"])
        cv2.imwrite(str(path), with_label(img, f"victim {i}"))
        pdf_items.append((img, f"Victim {i}", f"ArUco {p['aruco_dictionary']}, ID {i}"))

    pages = write_pdf(pdf_items, out / "markers.pdf", args.size_cm)
    print(f"{len(node_qr_texts(world))} node QR codes and {len(ids)} victim markers written to {out}")
    print(f"Printable PDF: {out / 'markers.pdf'} ({pages} A4 pages, print at 100% / actual size)")


if __name__ == "__main__":
    main()

"""Register the toy figures used as victims, using the robot camera, in the arena lighting.

Steps (click the camera window first so it receives the keys):
  b      with NO doll in view, learn the arena background from the whole frame. Press it a few
         times while pointing the camera at different parts of the arena (floor, walls, shadows).
  space  with ONE doll in view, freeze the frame, drag a tight box around the doll, press Enter,
         then type its name in the terminal. Everything outside the box is also learned as
         background. Repeat 3-5 times per doll (front, sides, back), always with the same name.
  t      toggle live test: red boxes are dolls found; grey boxes are rejected blobs with the
         closest doll and the reason ("far" = colours do not match well enough, "small" = blob
         too small, "duplicate" = a better blob of that doll exists, "overlap" = another doll
         matched the same region better).
  m      toggle the probability view: bright = colours typical of some registered doll.
  f      save the raw camera frame to recordings/ (to send for offline debugging).
  s      save the gallery.
  q      quit (saves if there are unsaved changes).

Usage:
    python -m tools.register_dolls
    python -m tools.register_dolls --source 2 --gallery victims/gallery.npz
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from sar.camera import CameraSource
from sar.config import load_config, resolve
from sar.dolls import WORK_WIDTH, DollDetector, DollGallery

WINDOW = "register dolls"


def select_box(frame: np.ndarray, prompt: str) -> tuple[int, int, int, int] | None:
    print(prompt)
    x, y, w, h = cv2.selectROI(WINDOW, frame, showCrosshair=False)
    return (int(x), int(y), int(w), int(h)) if w > 0 and h > 0 else None


def print_gallery(gallery: DollGallery) -> None:
    if not gallery.dolls:
        print("No dolls registered yet.")
    else:
        print("Registered dolls:", ", ".join(f"{d.name} ({d.samples} views)" for d in gallery.dolls))
    print(f"Background pixels learned: {int(gallery.background.sum())}")


def make_detector(gallery: DollGallery, cfg: dict) -> DollDetector:
    return DollDetector(
        gallery,
        max_distance=cfg.get("max_distance", 0.7),
        min_area=cfg.get("min_area", 0.003),
        probability=cfg.get("probability", 0.6),
    )


def main() -> None:
    cfg = load_config()
    dolls_cfg = cfg["perception"]["dolls"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None, help="webcam index, stream URL or video file")
    parser.add_argument("--gallery", default=dolls_cfg["gallery"])
    args = parser.parse_args()

    path = resolve(args.gallery)
    gallery = DollGallery()
    if path.exists():
        try:
            gallery = DollGallery.load(path)
            print(f"Loaded {path}")
        except ValueError as e:
            print(e)
            return
    print_gallery(gallery)
    print(__doc__.split("Usage:")[0])

    source = args.source if args.source is not None else cfg["camera"]["source"]
    show_test, show_prob, dirty = False, False, False
    detector = make_detector(gallery, dolls_cfg)

    with CameraSource(source, cfg["camera"].get("width"), cfg["camera"].get("height")) as cam:
        while cam.running:
            frame, _ = cam.read()
            view = frame.copy()

            if gallery.dolls and show_prob:
                small = cv2.resize(frame, (WORK_WIDTH, round(frame.shape[0] * WORK_WIDTH / frame.shape[1])))
                bins = detector.bin_indices(small)
                prob = np.max([detector.probability_map(small, i, bins) for i in range(len(gallery.dolls))], axis=0)
                view = cv2.cvtColor(cv2.resize(prob, (frame.shape[1], frame.shape[0])), cv2.COLOR_GRAY2BGR)

            if gallery.dolls and show_test:
                blobs: list = []
                found = detector.detect(frame, debug=blobs)
                for m in blobs:
                    x, y, w, h = m.box
                    if m.accepted:
                        colour, label = (0, 0, 255), f"{m.name} d={m.distance:.2f}"
                    else:
                        colour, label = (160, 160, 160), f"{m.name}? d={m.distance:.2f} ({m.reason})"
                    cv2.rectangle(view, (x, y), (x + w, y + h), colour, 3)
                    cv2.putText(view, label, (x, max(60, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
                cv2.putText(view, f"blobs: {len(blobs)}  found: {len(found)}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            status = "b: background | space: add doll | t: test | m: probability | f: frame | s: save | q: quit"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("b"):
                gallery.add_background(frame)
                detector = make_detector(gallery, dolls_cfg)
                dirty = True
                print("Background learned from this frame (make sure no doll was in view).")
            elif key == ord(" "):
                box = select_box(frame, "Drag a tight box around the ONE doll in view and press Enter (Esc cancels).")
                if box:
                    name = input("Doll name (same name for every view of the same doll): ").strip()
                    if name:
                        try:
                            doll, fill = gallery.register(name, frame, box)
                            detector = make_detector(gallery, dolls_cfg)
                            dirty = True
                            print(f"Added a view of {doll.name} ({doll.samples} views). "
                                  f"The doll fills {fill:.0%} of the box (30-70% is typical).")
                        except ValueError as e:
                            print(e)
                print_gallery(gallery)
            elif key == ord("t"):
                show_test = not show_test
            elif key == ord("m"):
                show_prob = not show_prob
            elif key == ord("f"):
                out = resolve("recordings") / f"frame_{int(time.time())}.png"
                out.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(out), frame)
                print(f"Raw frame saved to {out}")
            elif key == ord("s"):
                gallery.save(path)
                dirty = False
                print(f"Saved {path}")
            elif key == ord("q"):
                break

    if dirty:
        gallery.save(path)
        print(f"Saved {path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

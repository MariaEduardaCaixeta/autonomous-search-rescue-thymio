"""Register the toy figures used as victims, using the robot camera.

Steps (window focused):
  b      drag a box over EMPTY cardboard (floor or wall), then press Enter: learns the cardboard colour.
         Do this first, in the arena lighting.
  space  freeze the frame, drag a box around ONE doll standing on the cardboard, press Enter,
         then type its name in the terminal. Repeat 3-5 times per doll, turning it a bit each time.
  t      toggle live test: dolls found are boxed in red with their name; grey boxes are blobs
         that were rejected, with the closest doll and why ("far" = colours too different,
         "small" = blob too small).
  m      toggle the foreground view (what the detector considers "not cardboard").
  f      save the raw camera frame to recordings/ (to send for offline debugging).
  s      save the gallery.
  q      quit (saves if there are unsaved changes).

Usage:
    python -m tools.register_dolls
    python -m tools.register_dolls --source 2 --gallery victims/gallery.npz
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from sar.camera import CameraSource
from sar.config import load_config, resolve
from sar.dolls import CardboardModel, DollDetector, DollGallery

WINDOW = "register dolls"


def select_box(frame: np.ndarray, prompt: str) -> tuple[int, int, int, int] | None:
    print(prompt)
    x, y, w, h = cv2.selectROI(WINDOW, frame, showCrosshair=False)
    return (int(x), int(y), int(w), int(h)) if w > 0 and h > 0 else None


def print_gallery(gallery: DollGallery | None) -> None:
    if gallery is None or not gallery.dolls:
        print("No dolls registered yet.")
        return
    print("Registered dolls:", ", ".join(f"{d.name} ({d.samples} views)" for d in gallery.dolls))
    print("Cardboard colour (Lab):", gallery.cardboard.lab_mean.round(1))


def main() -> None:
    cfg = load_config()
    dolls_cfg = cfg["perception"]["dolls"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None, help="webcam index, stream URL or video file")
    parser.add_argument("--gallery", default=dolls_cfg["gallery"])
    args = parser.parse_args()

    path = resolve(args.gallery)
    gallery = DollGallery.load(path) if path.exists() else None
    if gallery:
        print(f"Loaded {path}")
    print_gallery(gallery)
    print(__doc__.split("Usage:")[0])

    source = args.source if args.source is not None else cfg["camera"]["source"]
    show_test, show_mask, dirty = False, False, False

    with CameraSource(source, cfg["camera"].get("width"), cfg["camera"].get("height")) as cam:
        while cam.running:
            frame, _ = cam.read()
            view = frame.copy()

            if gallery is not None and show_mask:
                small = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])))
                mask = cv2.resize(gallery.cardboard.foreground(small), (frame.shape[1], frame.shape[0]))
                view[mask == 0] = (view[mask == 0] * 0.25).astype(np.uint8)

            if gallery is not None and show_test:
                detector = DollDetector(gallery, dolls_cfg.get("max_distance", 0.6), dolls_cfg.get("min_area", 0.003))
                blobs: list = []
                found = detector.detect(frame, debug=blobs)
                found_ids = {id(m) for m in found}
                for m in blobs:
                    x, y, w, h = m.box
                    if id(m) in found_ids:
                        colour, label = (0, 0, 255), f"{m.name} d={m.distance:.2f}"
                    else:
                        # Rejected: grey box with the closest doll and its distance.
                        why = "small" if m.distance <= detector.max_distance else "far"
                        colour, label = (160, 160, 160), f"{m.name}? d={m.distance:.2f} ({why})"
                    cv2.rectangle(view, (x, y), (x + w, y + h), colour, 3)
                    cv2.putText(view, label, (x, max(60, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
                cv2.putText(view, f"blobs: {len(blobs)}  found: {len(found)}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            status = "b: cardboard" if gallery is None else "space: add doll view | t: test | m: mask | s: save | q: quit"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("b"):
                box = select_box(frame, "Drag a box over empty cardboard and press Enter.")
                if box:
                    x, y, w, h = box
                    cardboard = CardboardModel.from_sample(frame[y:y + h, x:x + w])
                    if gallery is None:
                        gallery = DollGallery(cardboard)
                    else:
                        gallery.cardboard = cardboard
                    dirty = True
                    print("Cardboard colour learned (Lab):", cardboard.lab_mean.round(1))
            elif key == ord(" "):
                if gallery is None:
                    print("Press b first to learn the cardboard colour.")
                    continue
                box = select_box(frame, "Drag a box around ONE doll and press Enter.")
                if box:
                    name = input("Doll name (e.g. red_suit): ").strip()
                    if name:
                        try:
                            doll = gallery.register(name, frame, box)
                            dirty = True
                            print(f"Added a view of {doll.name} ({doll.samples} views).")
                            x, y, w, h = box
                            small = cv2.resize(frame[y:y + h, x:x + w], None, fx=640 / frame.shape[1], fy=640 / frame.shape[1])
                            cover = cv2.countNonZero(gallery.cardboard.foreground(small)) / max(1, small.shape[0] * small.shape[1])
                            print(f"  {cover:.0%} of the box is 'not cardboard' (a doll usually covers 20-60%;"
                                  " near 100% means the cardboard sample is wrong, press b again).")
                        except ValueError as e:
                            print(e)
                print_gallery(gallery)
            elif key == ord("t"):
                show_test = not show_test
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("f"):
                import time

                out = resolve("recordings") / f"frame_{int(time.time())}.png"
                out.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(out), frame)
                print(f"Raw frame saved to {out}")
            elif key == ord("s") and gallery is not None:
                gallery.save(path)
                dirty = False
                print(f"Saved {path}")
            elif key == ord("q"):
                break

    if dirty and gallery is not None:
        gallery.save(path)
        print(f"Saved {path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

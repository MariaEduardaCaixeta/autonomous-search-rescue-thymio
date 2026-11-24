"""M1 demo: live video with detected nodes and victims drawn on top.

Usage:
    python -m tools.perception_demo --list          # which webcam indices open
    python -m tools.perception_demo                 # source from config.yaml
    python -m tools.perception_demo --source 1
    python -m tools.perception_demo --source recordings/corridor.mp4

Keys: q quits, s saves a screenshot, r toggles QR detection (to compare FPS with ArUco only).
"""
from __future__ import annotations

import argparse
import time

import cv2

from sar.camera import CameraSource, list_cameras
from sar.config import load_config
from sar.perception import Detector, draw


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None, help="webcam index, stream URL or video file")
    parser.add_argument("--list", action="store_true", help="list webcam indices and exit")
    args = parser.parse_args()

    if args.list:
        print("Webcams that open:", list_cameras())
        return

    source = args.source if args.source is not None else cfg["camera"]["source"]
    detector = Detector.from_config(cfg)
    use_qr = True
    last = time.monotonic()
    fps = 0.0

    with CameraSource(source, cfg["camera"].get("width"), cfg["camera"].get("height")) as cam:
        while cam.running:
            frame, t_frame = cam.read()
            perception = detector.detect(frame, qr=use_qr)
            out = draw(frame, perception)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            age_ms = (now - t_frame) * 1000
            status = f"{fps:4.1f} FPS | frame age {age_ms:3.0f} ms | QR {'on' if use_qr else 'off'}"
            cv2.putText(out, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("thymio-sar perception", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                name = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(name, out)
                print("saved", name)
            if key == ord("r"):
                use_qr = not use_qr
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

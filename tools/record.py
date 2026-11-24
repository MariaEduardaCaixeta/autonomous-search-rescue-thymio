"""Record the camera (and optionally the IR sensors while driving by hand) for offline tests.

Usage:
    python -m tools.record                       # camera only -> recordings/<time>.mp4
    python -m tools.record --robot               # + IR log, drive with the keyboard

Keys (in the video window): w/s forward/back, a/d turn left/right, space stop, q quit.
The video plays back at its real frame rate with `--source recordings/<file>.mp4` in
tools/perception_demo or sar.main, so perception can be tuned at home. The CSV has one row per
frame: time, the 7 IR readings and the wheel targets.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from sar.camera import CameraSource
from sar.config import ROOT, load_config


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None)
    parser.add_argument("--robot", action="store_true", help="connect to the Thymio, log IR, drive by keyboard")
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / time.strftime("%Y%m%d-%H%M%S")
    source = args.source if args.source is not None else cfg["camera"]["source"]
    speed = cfg["robot"]["cruise_speed"]
    turn = cfg["robot"]["turn_speed"]

    def session(robot=None):
        writer = None
        log = None
        target = [0, 0]
        with CameraSource(source, cfg["camera"].get("width"), cfg["camera"].get("height")) as cam:
            csv_file = open(f"{stem}.csv", "w", newline="") if robot else None
            if csv_file:
                log = csv.writer(csv_file)
                log.writerow(["t", *[f"prox{i}" for i in range(7)], "left", "right"])
            t0 = time.monotonic()
            try:
                while cam.running:
                    frame, _ = cam.read()
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                    writer.write(frame)
                    if log is not None:
                        log.writerow([round(time.monotonic() - t0, 3), *robot.prox(), *target])
                    cv2.imshow("record (q quits)", frame)
                    key = cv2.waitKey(max(int(1000 / args.fps), 1)) & 0xFF
                    if key == ord("q"):
                        break
                    keys = {ord("w"): (speed, speed), ord("s"): (-speed, -speed),
                            ord("a"): (-turn, turn), ord("d"): (turn, -turn), ord(" "): (0, 0)}
                    if robot is not None and key in keys:
                        target[:] = keys[key]
                        yield target
                    elif robot is not None:
                        yield None
            finally:
                if writer is not None:
                    writer.release()
                if csv_file:
                    csv_file.close()
                cv2.destroyAllWindows()

    if not args.robot:
        for _ in session():
            pass
    else:
        from sar.robot import ThymioRobot

        robot = ThymioRobot(emergency_threshold=cfg["robot"]["emergency_stop_threshold"])

        async def run():
            await robot.connect()
            try:
                for target in session(robot):
                    if target is not None:
                        await robot.set_speed(*target)
                    await robot.sleep(0.001)
            finally:
                await robot.close()

        robot.client.run_async_program(run)
    print(f"Saved {Path(f'{stem}.mp4').relative_to(ROOT)}" + (" and .csv" if args.robot else ""))


if __name__ == "__main__":
    main()

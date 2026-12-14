"""M2 calibration on the real Thymio: odometry turns, corridor following, IR readings.

Usage (Thymio Suite open, dongle plugged in):
    python -m tools.nav_check ir                 # print IR readings (place the robot in a corridor)
    python -m tools.nav_check turn --angle 360   # turn by odometry; compare with the real angle
    python -m tools.nav_check drive --cm 30      # drive straight by odometry; measure the real distance
    python -m tools.nav_check follow --seconds 10   # corridor following only (obstacles stop it)

Calibrating (values go to the `navigation` section of config.yaml):
- turn: if the robot really turned R degrees when asked for A,
  new wheel_base_cm = wheel_base_cm * A / R.
- drive: if it really drove D cm when asked for C, new speed_to_cms = speed_to_cms * D / C,
  then recalibrate the turn (wheel_base_cm depends on it).
- follow: the robot should stay centred without zig-zagging. Zig-zag -> lower wall_gain;
  slow to correct -> raise it. With one wall, wall_target is the reading it keeps.
"""
from __future__ import annotations

import argparse
import time

from sar import navigation as nav
from sar.config import load_config
from sar.navigation import DriveTask, NavParams, Odometry, TurnTask
from sar.robot import ThymioRobot


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ir")
    t = sub.add_parser("turn")
    t.add_argument("--angle", type=float, default=360.0, help="degrees, positive = right")
    d = sub.add_parser("drive")
    d.add_argument("--cm", type=float, default=30.0)
    f = sub.add_parser("follow")
    f.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    params = NavParams.from_config(cfg)
    robot = ThymioRobot(emergency_threshold=cfg["robot"]["emergency_stop_threshold"],
                        wheel_trim=cfg["robot"].get("wheel_trim", 0.0))
    odom = Odometry(params)
    period = 0.05

    async def loop(step) -> None:
        last = time.monotonic()
        while True:
            now = time.monotonic()
            odom.update(*robot.wheel_speeds(), now - last)
            last = now
            speeds = step()
            if speeds is None:
                break
            await robot.set_speed(*speeds)
            await robot.sleep(period)
        await robot.stop()

    async def run() -> None:
        await robot.connect()
        try:
            if args.cmd == "ir":
                for _ in range(100):
                    prox = robot.prox()
                    left, right = nav.side_walls(prox)
                    print(f"prox {prox} | left {left} right {right} front {nav.front_reading(prox)}")
                    await robot.sleep(0.2)
            elif args.cmd == "turn":
                task = TurnTask.by(odom, args.angle, params)
                await loop(lambda: task.step(odom))
                await robot.sleep(0.5)
                print(f"Asked {args.angle:.0f} deg; odometry says {odom.theta:.1f} deg. "
                      f"Measure the real angle R and set wheel_base_cm = "
                      f"{params.wheel_base_cm} * {args.angle:.0f} / R")
            elif args.cmd == "drive":
                task = DriveTask(odom, args.cm, params)
                await loop(lambda: task.step(odom))
                print(f"Asked {args.cm:.0f} cm; odometry says {odom.forward:.1f} cm. "
                      f"Measure the real distance D and set speed_to_cms = {params.speed_to_cms} * D / {args.cm:.0f}")
            elif args.cmd == "follow":
                end = time.monotonic() + args.seconds

                def step():
                    prox = robot.prox()
                    if time.monotonic() > end or nav.obstacle_ahead(prox, params):
                        return None
                    return nav.corridor_follow(prox, params)

                await loop(step)
                print(f"Drove {odom.distance:.0f} cm; heading changed {odom.theta:.1f} deg.")
        finally:
            await robot.close()

    robot.client.run_async_program(run)


if __name__ == "__main__":
    main()

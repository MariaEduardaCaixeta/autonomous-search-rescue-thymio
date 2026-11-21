"""Hardware smoke test: connect to the Thymio, print IR readings, signal a victim, wiggle.

Usage (Thymio Suite open, dongle plugged in, robot on, nothing in front of it):
    python -m tools.robot_check
    python -m tools.robot_check --no-move
"""
from __future__ import annotations

import argparse

from sar.config import load_config
from sar.robot import ThymioRobot


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-move", action="store_true", help="do not drive the motors")
    args = parser.parse_args()

    robot = ThymioRobot(emergency_threshold=cfg["robot"]["emergency_stop_threshold"])

    async def run() -> None:
        print("Connecting to the Thymio Device Manager...")
        await robot.connect()
        print("Connected. Aseba rescue program loaded.")
        try:
            for _ in range(10):
                print("prox.horizontal:", robot.prox(), "| estop:", robot.emergency_stopped())
                await robot.sleep(0.2)

            print("Signalling a victim (red blink + beep)...")
            await robot.signal_victim()
            await robot.sleep(2.0)

            if not args.no_move:
                speed = cfg["robot"]["turn_speed"]
                print("Turning right, then left...")
                await robot.set_speed(speed, -speed)
                await robot.sleep(1.0)
                await robot.set_speed(-speed, speed)
                await robot.sleep(1.0)
        finally:
            await robot.close()
            print("Motors stopped, robot unlocked.")

    robot.client.run_async_program(run)


if __name__ == "__main__":
    main()

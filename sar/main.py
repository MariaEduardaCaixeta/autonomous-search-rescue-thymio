"""Run a full search and rescue mission (M3), on the Thymio or in the simulator.

    python -m sar.main                         # real robot: scan every room
    python -m sar.main --truth red_suit:B,silver_robot:C   # score the run in the report
    python -m sar.main --sim                   # simulator (scenarios/sim_example.yaml)
    python -m sar.main --sim --scenario scenarios/blocked.yaml

Real runs need Thymio Suite open, the dongle plugged in, the iPhone camera and a doll gallery
(python -m tools.register_dolls). A window shows the camera with detections and the current
state; press q or Esc in it to abort (the robot stops). The report goes to runs/<timestamp>/.
"""
from __future__ import annotations

import argparse
import asyncio
import time

from .config import load_config, resolve
from .controller import MissionController, MissionParams
from .mission import MissionProgress
from .navigation import NavParams, Odometry
from .report import build_report, to_markdown, write_report
from .runner import Tick, run_mission
from .world_map import WorldMap


def parse_truth(text: str | None) -> dict | None:
    """'red_suit:B,silver_robot:C' -> {"victims": {"red_suit": "B", "silver_robot": "C"}}."""
    if not text:
        return None
    victims = {}
    for item in text.split(","):
        name, _, room = item.partition(":")
        if name.strip() and room.strip():
            victims[name.strip()] = room.strip()
    return {"victims": victims}


def make_controller(cfg: dict) -> MissionController:
    world = WorldMap.load(resolve(cfg["map"]))
    nav_params = NavParams.from_config(cfg)
    return MissionController(
        world,
        MissionProgress(world),
        Odometry(nav_params),
        nav_params,
        MissionParams.from_config(cfg),
    )


def run_sim(cfg: dict, args) -> tuple[MissionController, dict | None]:
    import yaml

    from .sim import SimArena, SimRobot, SimVictim

    with open(resolve(args.scenario), encoding="utf-8") as f:
        scenario = yaml.safe_load(f) or {}
    # The simulator models a junction as a point, so the drive to the centre of a real 40 cm
    # junction would take the simulated robot into the next corridor's wall.
    cfg = {**cfg, "mission": {**cfg.get("mission", {}), "junction_forward_cm": 0}}
    controller = make_controller(cfg)
    victims = [
        SimVictim(i, v["room"], float(v["angle"]), v.get("name", f"victim{i}"))
        for i, v in enumerate(scenario.get("victims", []))
    ]
    arena = SimArena(
        WorldMap.load(resolve(cfg["map"])),
        victims=victims,
        obstacles={frozenset(o) for o in scenario.get("obstacles", [])},
        corridor_cm=scenario.get("corridor_cm", 50.0),
        room_radius_cm=scenario.get("room_radius_cm", 35.0),
        turn_scale=scenario.get("turn_scale", 1.0),
        nav=controller.np,
    )
    asyncio.run(run_mission(SimRobot(arena), arena.perceive, controller,
                            max_time=args.max_time, simulated=True))
    truth = {"victims": {v.name: v.room for v in victims}}
    return controller, truth


def run_real(cfg: dict, args) -> tuple[MissionController, dict | None]:
    import cv2

    from .camera import CameraSource
    from .perception import Detector, draw
    from .robot import ThymioRobot

    controller = make_controller(cfg)
    detector = Detector.from_config(cfg)
    robot = ThymioRobot(emergency_threshold=cfg["robot"]["emergency_stop_threshold"],
                        wheel_trim=cfg["robot"].get("wheel_trim", 0.0))
    source = args.source if args.source is not None else cfg["camera"]["source"]
    cam = CameraSource(source, cfg["camera"].get("width"), cfg["camera"].get("height"))
    writer = None
    latest = {}

    stale_after = cfg["camera"].get("stale_after", 0.5)

    def perceive():
        frame, t = cam.read()
        latest["frame"] = frame
        if time.monotonic() - t > stale_after:
            return None  # camera paused: the runner stops the robot until frames come back
        return detector.detect(frame)

    def on_tick(tick: Tick) -> bool:
        nonlocal writer
        frame = latest.get("frame")
        if frame is None:
            return False
        out = draw(frame, tick.perception)
        found = len(controller.progress.victims)
        text = f"{tick.state} | node {controller.node} facing {controller.heading} | victims {found} | t {tick.t:.0f}s"
        cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if args.record:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            writer.write(out)
        if args.no_window:
            return False
        cv2.imshow("thymio-sar mission", out)
        key = cv2.waitKey(1) & 0xFF
        return key in (ord("q"), 27)

    async def program():
        await robot.connect()
        print("Connected to the Thymio. Mission starting.")
        try:
            await run_mission(robot, perceive, controller, period=cfg.get("mission", {}).get("period", 0.1),
                              max_time=args.max_time, on_tick=on_tick)
        finally:
            await robot.close()

    try:
        robot.client.run_async_program(program)
    finally:
        cam.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    return controller, parse_truth(args.truth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="run in the simulator")
    parser.add_argument("--scenario", default="scenarios/sim_example.yaml", help="simulator scenario")
    parser.add_argument("--truth", default=None, help="ground truth for scoring, e.g. red_suit:B,silver_robot:C")
    parser.add_argument("--source", default=None, help="camera override (index, URL or video file)")
    parser.add_argument("--max-time", type=float, default=900.0, help="abort after this many seconds")
    parser.add_argument("--record", default=None, help="save the annotated video to this .mp4 file")
    parser.add_argument("--no-window", action="store_true", help="do not open the video window")
    parser.add_argument("--out", default="runs", help="where to write the reports")
    args = parser.parse_args()

    cfg = load_config()
    t0 = time.monotonic()
    controller, truth = run_sim(cfg, args) if args.sim else run_real(cfg, args)
    if args.truth:
        truth = parse_truth(args.truth)
    report = build_report(controller, truth, extra={"simulated": args.sim,
                                                    "wall_time_s": round(time.monotonic() - t0, 2)})
    run_dir = write_report(report, resolve(args.out))
    print(to_markdown(report))
    print(f"Report saved to {run_dir}")


if __name__ == "__main__":
    main()

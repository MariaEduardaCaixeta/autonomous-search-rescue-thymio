"""End-to-end missions in the simulator: planning, corridors, rooms, victims, end criterion."""
import asyncio

import pytest
import yaml

from sar.config import ROOT
from sar.controller import MissionController
from sar.mission import MissionProgress
from sar.navigation import Odometry
from sar.report import build_report, to_markdown, write_report
from sar.runner import run_mission
from sar.sim import SimArena, SimRobot, SimVictim
from sar.world_map import WorldMap

ARENA = ROOT / "maps" / "arena.yaml"
VICTIMS = [
    SimVictim(0, "B", 90, "red_suit"),
    SimVictim(1, "C", 200, "silver_robot"),
    SimVictim(2, "C", 300, "yellow_coat"),
]


def simulate(map_path=ARENA, victims=VICTIMS, obstacles=(), turn_scale=1.0, max_time=900):
    arena = SimArena(WorldMap.load(map_path), victims=list(victims),
                     obstacles={frozenset(o) for o in obstacles}, turn_scale=turn_scale)
    world = WorldMap.load(map_path)
    c = MissionController(world, MissionProgress(world), Odometry())
    asyncio.run(run_mission(SimRobot(arena), arena.perceive, c, simulated=True, max_time=max_time))
    return c, arena


def found(c):
    return {v.name: v.node for v in c.progress.victims.values()}


def test_mission_scans_every_room_and_finds_all_victims():
    c, arena = simulate()
    assert c.end_reason == "all_reachable_rooms_visited"
    assert c.progress.visited_rooms == {"A", "B", "C", "D"}
    assert found(c) == {"red_suit": "B", "silver_robot": "C", "yellow_coat": "C"}
    # Every beep happened in front of the right victim, once per victim.
    assert sorted(s["victim_id"] for s in arena.signals) == [0, 1, 2]
    assert c.collisions == 0


def test_blocked_corridor_is_removed_and_mission_ends_cleanly():
    c, _ = simulate(obstacles=[("I1", "A")])
    assert ("I1", "A") in c.progress.blocked_edges
    assert "A" not in c.progress.visited_rooms
    assert c.progress.visited_rooms == {"B", "C", "D"}
    assert c.end_reason == "all_reachable_rooms_visited"


@pytest.mark.parametrize("turn_scale", [0.93, 1.07, 1.15])
def test_survives_miscalibrated_turns(turn_scale):
    c, _ = simulate(turn_scale=turn_scale)
    assert c.end_reason == "all_reachable_rooms_visited"
    assert len(found(c)) == 3


def test_replans_around_a_blocked_corridor_through_a_loop(tmp_path):
    # S - I1 - I2 - C is the shortest way to C; I1 - J - K - I2 is the detour. Room A hangs off K.
    layout = {
        "start": "S", "start_heading": "E",
        "nodes": {
            "S": {"type": "start", "exits": {"E": "I1"}},
            "I1": {"type": "junction", "exits": {"W": "S", "E": "I2", "S": "J"}},
            "I2": {"type": "junction", "exits": {"W": "I1", "N": "C", "S": "K"}},
            "J": {"type": "junction", "exits": {"N": "I1", "E": "K"}},
            "K": {"type": "junction", "exits": {"W": "J", "N": "I2", "S": "A"}},
            "A": {"type": "room", "exits": {"N": "K"}},
            "C": {"type": "room", "exits": {"S": "I2"}},
        },
    }
    path = tmp_path / "loop.yaml"
    path.write_text(yaml.safe_dump(layout))
    victims = [SimVictim(0, "C", 0, "red_suit")]
    c, _ = simulate(map_path=path, victims=victims, obstacles=[("I1", "I2")])
    assert ("I1", "I2") in c.progress.blocked_edges or ("I2", "I1") in c.progress.blocked_edges
    assert c.progress.visited_rooms == {"A", "C"}
    assert found(c) == {"red_suit": "C"}
    assert "K" in c.progress.route  # took the detour


def test_report_scores_against_ground_truth(tmp_path):
    c, _ = simulate()
    truth = {"victims": {"red_suit": "B", "silver_robot": "C", "yellow_coat": "D"}}
    report = build_report(c, truth)
    r = report["metrics"]["recognition"]
    assert r["correct"] == ["red_suit", "silver_robot"]
    assert r["wrong_room"] == ["yellow_coat"]
    assert report["metrics"]["end_declared_correctly"] is True
    assert report["metrics"]["distance_cm"] > 100
    md = to_markdown(report)
    assert "| 1 | red_suit | B |" in md
    run_dir = write_report(report, tmp_path)
    assert (run_dir / "report.json").exists() and (run_dir / "report.md").exists()


def test_robot_waits_while_the_camera_is_paused():
    arena = SimArena(WorldMap.load(ARENA), victims=list(VICTIMS))
    world = WorldMap.load(ARENA)
    c = MissionController(world, MissionProgress(world), Odometry())
    robot = SimRobot(arena)
    ticks = {"n": 0}
    paused_speeds = []

    def perceive():
        ticks["n"] += 1
        if 301 <= ticks["n"] < 400:  # a 10 s camera pause in the middle of the mission
            paused_speeds.append(robot.wheel_speeds())  # set on the previous (paused) tick
            return None
        return arena.perceive()

    asyncio.run(run_mission(robot, perceive, c, simulated=True, max_time=900))
    assert c.end_reason == "all_reachable_rooms_visited"
    assert found(c) == {"red_suit": "B", "silver_robot": "C", "yellow_coat": "C"}
    kinds = [e.kind for e in c.events]
    assert kinds.count("camera_paused") == 1 and kinds.count("camera_resumed") == 1
    assert all(speeds == (0, 0) for speeds in paused_speeds[1:])

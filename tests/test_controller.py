"""State machine tests with scripted observations (no simulator)."""
import numpy as np
import pytest

from sar.config import ROOT
from sar.controller import MissionController, Observation, State
from sar.mission import MissionProgress
from sar.navigation import Odometry
from sar.perception import NodeSighting, Perception, VictimSighting
from sar.world_map import WorldMap

FRAME = (720, 1280)
CORRIDOR = [1500, 0, 0, 0, 1500, 0, 0]


def box(area, offset=0.0):
    h, w = FRAME
    s = (area * h * w) ** 0.5 / 2
    cx, cy = w / 2 * (1 + offset), h / 2
    return np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]], np.float32)


def qr(node, heading, area=0.05):
    return NodeSighting(box(area), FRAME, node=node, heading=heading, raw=f"{node}:{heading}")


def victim(i, area=0.01, offset=0.0, name=""):
    return VictimSighting(box(area, offset), FRAME, victim_id=i, name=name)


@pytest.fixture
def ctl():
    world = WorldMap.load(ROOT / "maps" / "arena.yaml")
    return MissionController(world, MissionProgress(world), Odometry())


def tick(c, perception=None, prox=None, dt=0.1, estop=False):
    cmd = c.step(Observation(perception or Perception(), prox or CORRIDOR, dt, estop))
    c.odom.update(cmd.left, cmd.right, dt)
    return cmd


def test_start_plans_and_drives_east(ctl):
    tick(ctl)  # AT_NODE: plan S -> I1, no turn needed
    cmd = tick(ctl)
    assert ctl.state == State.EXPLORING
    assert ctl.edge == ("S", "I1")
    assert cmd.left == cmd.right > 0
    plan = next(e for e in ctl.events if e.kind == "plan")
    assert plan.data["path"][:2] == ["S", "I1"]


def test_qr_of_next_node_leads_to_arrival_and_turn(ctl):
    tick(ctl), tick(ctl)
    tick(ctl, Perception(nodes=[qr("I1", "E", 0.01)]))
    assert ctl.state == State.ARRIVING
    tick(ctl, Perception(nodes=[qr("I1", "E", 0.05)]))
    assert ctl.node == "I1" and ctl.heading == "E"
    # Next: room A to the North -> turn left (negative theta).
    for _ in range(3):
        tick(ctl)
    assert ctl.state == State.TURNING
    for _ in range(200):
        tick(ctl)
        if ctl.state == State.EXPLORING:
            break
    assert ctl.edge == ("I1", "A")
    assert ctl.heading == "N"
    assert ctl.odom.theta == pytest.approx(-90, abs=4)


def test_unexpected_qr_relocalises(ctl):
    tick(ctl), tick(ctl)
    tick(ctl, Perception(nodes=[qr("I2", "E", 0.05)]))  # expected I1, saw I2
    assert ctl.node == "I2"
    assert any(e.kind == "relocalised" for e in ctl.events)


def test_victim_needs_consecutive_frames_and_is_signalled_once():
    world = WorldMap.load(ROOT / "maps" / "arena.yaml")
    c = MissionController(world, MissionProgress(world), Odometry())
    c.node, c.heading = "B", "S"
    c._start_scan()
    tick(c, Perception(victims=[victim(7, name="doll")]), prox=[0] * 7)
    assert c.state == State.SCANNING  # one frame is not enough
    tick(c, Perception(victims=[victim(7, name="doll")]), prox=[0] * 7)
    assert c.state == State.APPROACHING
    signals = 0
    for _ in range(100):
        cmd = tick(c, Perception(victims=[victim(7, area=0.05, name="doll")]), prox=[0] * 7)
        signals += cmd.signal_victim
    assert signals == 1
    assert c.progress.victims[7].node == "B"
    assert c.progress.victims[7].name == "doll"


def test_emergency_stops_are_counted(ctl):
    tick(ctl, estop=True)
    tick(ctl, estop=True)
    tick(ctl, estop=False)
    tick(ctl, estop=True)
    assert ctl.collisions == 2


def test_known_count_finishes_right_after_last_victim():
    world = WorldMap.load(ROOT / "maps" / "arena.yaml")
    c = MissionController(world, MissionProgress(world, expected_victims=1), Odometry())
    c.node, c.heading = "A", "N"
    c._start_scan()
    for _ in range(300):
        tick(c, Perception(victims=[victim(3, area=0.05)]), prox=[0] * 7)
        if c.done:
            break
    assert c.done
    assert c.end_reason == "all_expected_victims_found"

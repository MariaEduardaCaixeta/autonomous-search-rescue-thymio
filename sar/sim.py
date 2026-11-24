"""A small simulator of the arena, to test the whole mission without a robot or camera.

It is not a physics engine. The arena is the map graph: corridors have a length, junctions are
points and rooms are discs with a door. The robot moves with the same differential-drive
kinematics the odometry assumes (optionally miscalibrated, so turns are not perfect), and the
simulator synthesises what the real sensors would report:

- IR: corridor walls on both sides (the reading changes with the angle to the corridor, which is
  what makes wall following correct the heading), walls at dead ends, obstacles, room walls.
- Camera: QR codes "NODE:HEADING" when the robot faces a node from close enough, and victims
  inside rooms within the field of view, with their offset and apparent size.

It drives the real `MissionController`, so a passing simulated mission exercises the planning,
the state machine, the room scan, the approach and the end criterion together.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .navigation import NavParams, wrap180
from .perception import NodeSighting, Perception, VictimSighting
from .world_map import HEADINGS, OPPOSITE, WorldMap

ANGLE = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
FRAME = (720, 1280)  # (height, width) of the simulated camera


def _unit(theta: float) -> np.ndarray:
    r = math.radians(theta)
    return np.array([math.sin(r), math.cos(r)])  # x = East, y = North


def _cardinal(theta: float, tolerance: float = 30.0) -> str | None:
    for h in HEADINGS:
        if abs(wrap180(theta - ANGLE[h])) <= tolerance:
            return h
    return None


def _box(area: float, offset_x: float) -> np.ndarray:
    h, w = FRAME
    side = math.sqrt(max(area, 1e-6) * h * w)
    cx = w / 2 * (1 + offset_x)
    cy = h / 2
    s = side / 2
    return np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]], np.float32)


@dataclass
class SimVictim:
    victim_id: int
    room: str
    angle: float  # direction from the room centre, degrees clockwise from North
    name: str = ""


@dataclass
class SimArena:
    world: WorldMap  # physical layout (keep it separate from the controller's map)
    victims: list[SimVictim] = field(default_factory=list)
    obstacles: set[frozenset[str]] = field(default_factory=set)  # corridors physically blocked
    corridor_cm: float = 50.0
    room_radius_cm: float = 35.0
    fov_deg: float = 60.0
    turn_scale: float = 1.0  # real rotation / rotation assumed by the odometry
    nav: NavParams = field(default_factory=NavParams)

    # Robot state.
    theta: float = 0.0
    at: str | None = None  # node the robot is at (junction/start) or in (room)
    edge: tuple[str, str] | None = None
    progress: float = 0.0  # cm from edge[0] along the corridor
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))  # in rooms, relative to the centre
    left: int = 0
    right: int = 0
    t: float = 0.0
    signals: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.at is None and self.edge is None:
            self.at = self.world.start
            self.theta = ANGLE[self.world.start_heading]

    # ---------------------------------------------------------------- geometry

    def _is_room(self, node: str | None) -> bool:
        return node is not None and self.world.nodes[node].type == "room"

    def _room_door(self, room: str) -> str:
        return next(iter(self.world.nodes[room].exits))

    def _edge_dir(self) -> str:
        assert self.edge is not None
        return self.world.direction_to(*self.edge)

    def _obstacle_limit(self) -> float | None:
        """How far along the current corridor the robot can go before hitting the obstacle."""
        if self.edge is None or frozenset(self.edge) not in self.obstacles:
            return None
        return self.corridor_cm / 2

    # ---------------------------------------------------------------- motion

    def set_speed(self, left: int, right: int) -> None:
        self.left, self.right = int(left), int(right)

    def advance(self, dt: float) -> None:
        self.t += dt
        if max(self.prox()[1:4]) > 4000 and self.left + self.right > 0:
            # Aseba emergency stop: forward motion is cancelled on the robot.
            self.left = self.right = 0
        vl = self.left * self.nav.speed_to_cms
        vr = self.right * self.nav.speed_to_cms
        omega = math.degrees((vl - vr) / self.nav.wheel_base_cm) * self.turn_scale
        self.theta += omega * dt
        ds = (vl + vr) / 2 * dt
        self._snap_to_node()
        if abs(ds) < 1e-9:
            return
        if self.edge is not None:
            self._move_on_edge(ds)
        elif self._is_room(self.at):
            self._move_in_room(ds)
        else:
            self._move_at_junction(ds)

    def _snap_to_node(self) -> None:
        """A robot turning at the mouth of a corridor is at the junction, not in the corridor."""
        if self.edge is None:
            return
        d = self._edge_dir()
        if _cardinal(self.theta, 30) in (d, OPPOSITE[d]):
            return
        frm, to = self.edge
        if self.progress <= 16.0 and not self._is_room(frm):
            self.at, self.edge, self.progress = frm, None, 0.0
        elif self.corridor_cm - self.progress <= 16.0 and not self._is_room(to):
            self.at, self.edge, self.progress = to, None, 0.0

    def _move_at_junction(self, ds: float) -> None:
        assert self.at is not None
        facing = _cardinal(self.theta)
        if facing is None:
            return
        move = facing if ds > 0 else OPPOSITE[facing]
        nb = self.world.nodes[self.at].exits.get(move)
        if nb is None:
            return  # wall
        self.edge = (self.at, nb)
        self.at = None
        self.progress = 0.0
        self._move_on_edge(ds)

    def _move_on_edge(self, ds: float) -> None:
        assert self.edge is not None
        delta = math.radians(self.theta - ANGLE[self._edge_dir()])
        self.progress += ds * math.cos(delta)
        limit = self._obstacle_limit()
        if limit is not None:
            self.progress = min(self.progress, limit - 3.0)
        frm, to = self.edge
        if self.progress <= 0:
            self.edge, self.at, self.progress = None, frm, 0.0
            if self._is_room(frm):
                self.pos = _unit(ANGLE[self._room_door(frm)]) * self.room_radius_cm * 0.9
        elif self.progress >= self.corridor_cm - 12.0:
            self.edge, self.at, self.progress = None, to, 0.0
            if self._is_room(to):
                self.pos = _unit(ANGLE[self._room_door(to)]) * self.room_radius_cm * 0.9

    def _move_in_room(self, ds: float) -> None:
        assert self.at is not None
        new = self.pos + ds * _unit(self.theta)
        r = float(np.linalg.norm(new))
        door = self._room_door(self.at)
        if r > self.room_radius_cm:
            bearing = math.degrees(math.atan2(new[0], new[1]))
            if abs(wrap180(bearing - ANGLE[door])) < 25 and _cardinal(self.theta) in (door, OPPOSITE[door]):
                nb = self.world.nodes[self.at].exits[door]
                self.edge, self.at, self.progress = (self.at, nb), None, 1.0
            return
        for v in self._room_victims():
            if np.linalg.norm(new - self._victim_pos(v)) < 6.0:
                return  # do not drive over a victim
        self.pos = new

    # ---------------------------------------------------------------- sensors

    def _room_victims(self) -> list[SimVictim]:
        return [v for v in self.victims if v.room == self.at]

    def _victim_pos(self, v: SimVictim) -> np.ndarray:
        return _unit(v.angle) * self.room_radius_cm * 0.8

    @staticmethod
    def _reading(dist: float) -> int:
        """IR value for an obstacle at `dist` cm (0 when farther than ~16 cm)."""
        return int(max(0.0, min(4500.0, 5000.0 - 300.0 * dist)))

    def _ray_in_room(self, theta: float) -> float:
        """Distance to the room wall (or a victim) along a ray; inf through the door."""
        u = _unit(theta)
        p = self.pos
        b = float(p @ u)
        c = float(p @ p) - self.room_radius_cm ** 2
        t_wall = -b + math.sqrt(max(b * b - c, 0.0))
        hit = p + t_wall * u
        bearing = math.degrees(math.atan2(hit[0], hit[1]))
        if abs(wrap180(bearing - ANGLE[self._room_door(self.at)])) < 20:
            t_wall = math.inf
        best = t_wall
        for v in self._room_victims():
            d = self._victim_pos(v) - p
            along = float(d @ u)
            if along > 0 and abs(float(d[0] * u[1] - d[1] * u[0])) < 4.0:
                best = min(best, along - 3.0)
        return best

    def prox(self) -> list[int]:
        out = [0] * 7
        if self.edge is not None:
            edge_angle = ANGLE[self._edge_dir()]
            delta = wrap180(self.theta - edge_angle)
            forward = abs(delta) <= 90
            if not forward:
                delta = wrap180(delta - 180)
            out[0] = int(min(4500, max(0, 1500 - 60 * delta)))
            out[4] = int(min(4500, max(0, 1500 + 60 * delta)))
            if abs(delta) > 25:
                out[1] = out[2] = out[3] = 3000
            limit = self._obstacle_limit()
            if limit is not None and forward:
                out[1] = out[2] = out[3] = max(out[2], self._reading(limit - self.progress))
        elif self._is_room(self.at):
            for i, a in enumerate((-40, -20, 0, 20, 40)):
                out[i] = self._reading(self._ray_in_room(self.theta + a))
        else:
            assert self.at is not None
            exits = self.world.nodes[self.at].exits
            facing = _cardinal(self.theta, 20)
            if facing is None:
                out[1] = out[2] = out[3] = 1500
            else:
                if facing not in exits:
                    out[1] = out[2] = out[3] = 3000
                left = HEADINGS[(HEADINGS.index(facing) - 1) % 4]
                right = HEADINGS[(HEADINGS.index(facing) + 1) % 4]
                out[0] = 0 if left in exits else 1500
                out[4] = 0 if right in exits else 1500
        return out

    def perceive(self) -> Perception:
        nodes: list[NodeSighting] = []
        victims: list[VictimSighting] = []
        half = self.fov_deg / 2
        if self.edge is not None:
            frm, to = self.edge
            d = self._edge_dir()
            delta = wrap180(self.theta - ANGLE[d])
            if abs(delta) < 20:
                target, remaining, heading = to, self.corridor_cm - self.progress, d
            elif abs(wrap180(delta - 180)) < 20:
                target, remaining, heading = frm, self.progress, OPPOSITE[d]
                delta = wrap180(delta - 180)
            else:
                target = None
            if target is not None and self._is_room(target):
                # A room's QR is on its back wall, beyond the door.
                remaining += 1.9 * self.room_radius_cm - 12.0
            if target is not None and remaining < 35:
                # Reaches node_close_area (0.04) about 14 cm before the node.
                area = min(0.3, 0.04 * (14.0 / max(remaining, 1.0)) ** 2)
                nodes.append(NodeSighting(_box(area, -delta / half), FRAME, node=target, heading=heading,
                                          raw=f"{target}:{heading}"))
        elif self._is_room(self.at):
            back = OPPOSITE[self._room_door(self.at)]
            delta = wrap180(self.theta - ANGLE[back])
            if abs(delta) < 25:
                dist = self.room_radius_cm - float(self.pos @ _unit(ANGLE[back]))
                area = min(0.3, 0.04 * (10.0 / max(dist, 1.0)) ** 2)
                nodes.append(NodeSighting(_box(area, -delta / half), FRAME, node=self.at, heading=back,
                                          raw=f"{self.at}:{back}"))
            for v in self._room_victims():
                d = self._victim_pos(v) - self.pos
                dist = float(np.linalg.norm(d))
                bearing = math.degrees(math.atan2(d[0], d[1]))
                diff = wrap180(bearing - self.theta)
                if abs(diff) < half and 3 < dist < 80:
                    area = min(0.3, 0.04 * (15.0 / dist) ** 2)
                    victims.append(VictimSighting(_box(area, diff / half), FRAME, victim_id=v.victim_id, name=v.name))
        else:
            assert self.at is not None
            facing = _cardinal(self.theta, 20)
            if facing is not None and OPPOSITE[facing] in self.world.nodes[self.at].exits:
                delta = wrap180(self.theta - ANGLE[facing])
                nodes.append(NodeSighting(_box(0.05, -delta / half), FRAME, node=self.at, heading=facing,
                                          raw=f"{self.at}:{facing}"))
        return Perception(nodes=nodes, victims=victims)

    def record_signal(self) -> None:
        """Which real victim was in front of the robot when it signalled (ground truth)."""
        best = None
        for v in self._room_victims():
            d = self._victim_pos(v) - self.pos
            diff = abs(wrap180(math.degrees(math.atan2(d[0], d[1])) - self.theta))
            dist = float(np.linalg.norm(d))
            if diff < self.fov_deg / 2 and (best is None or dist < best[1]):
                best = (v, dist)
        self.signals.append({
            "t": round(self.t, 2),
            "room": self.at,
            "victim_id": best[0].victim_id if best else None,
            "distance_cm": round(best[1], 1) if best else None,
        })


class SimRobot:
    """Same async interface as ThymioRobot, backed by a SimArena (time advances in `sleep`)."""

    def __init__(self, arena: SimArena):
        self.arena = arena

    async def connect(self) -> None:
        pass

    async def set_speed(self, left: float, right: float) -> None:
        self.arena.set_speed(int(max(-500, min(500, left))), int(max(-500, min(500, right))))

    async def stop(self) -> None:
        self.arena.set_speed(0, 0)

    def prox(self) -> list[int]:
        return self.arena.prox()

    def emergency_stopped(self) -> bool:
        return max(self.arena.prox()[1:4]) > 4000

    def wheel_speeds(self) -> tuple[int, int]:
        return self.arena.left, self.arena.right

    async def signal_victim(self) -> None:
        self.arena.record_signal()

    async def sleep(self, seconds: float) -> None:
        self.arena.advance(seconds)

    async def close(self) -> None:
        await self.stop()

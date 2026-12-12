"""Mission progress and end criterion.

The number of victims is not known in advance, so the mission ends only when every reachable
room has been scanned.

The state machine that drives the robot lives in sar/controller.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .world_map import WorldMap


@dataclass
class VictimRecord:
    victim_id: int
    node: str
    t: float  # seconds since mission start
    name: str = ""


@dataclass
class MissionProgress:
    world: WorldMap
    clock: Callable[[], float] = time.monotonic  # the controller swaps in its own mission clock
    started_at: float | None = None
    visited_rooms: set[str] = field(default_factory=set)
    victims: dict[int, VictimRecord] = field(default_factory=dict)
    route: list[str] = field(default_factory=list)
    blocked_edges: list[tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.started_at is None:
            self.started_at = self.clock()

    def elapsed(self) -> float:
        return self.clock() - self.started_at

    def arrive(self, node: str) -> None:
        if not self.route or self.route[-1] != node:
            self.route.append(node)

    def room_scanned(self, room: str) -> None:
        self.visited_rooms.add(room)

    def register_victim(self, victim_id: int, node: str, name: str = "") -> bool:
        """Return True if this is a new victim (and should therefore be signalled)."""
        if victim_id in self.victims:
            return False
        self.victims[victim_id] = VictimRecord(victim_id, node, round(self.elapsed(), 2), name)
        return True

    def next_path(self, current: str) -> list[str] | None:
        return self.world.nearest_unvisited_room(current, self.visited_rooms)

    def is_complete(self, current: str) -> bool:
        return self.next_path(current) is None

    def end_reason(self, current: str) -> str:
        if self.next_path(current) is None:
            return "all_reachable_rooms_visited"
        return "not_finished"

    def summary(self, current: str) -> dict:
        return {
            "victims_found": len(self.victims),
            "victims": [vars(v) for v in sorted(self.victims.values(), key=lambda v: v.t)],
            "rooms_visited": sorted(self.visited_rooms),
            "rooms_total": len(self.world.rooms),
            "route": self.route,
            "blocked_corridors": [list(e) for e in self.blocked_edges],
            "elapsed_s": round(self.elapsed(), 2),
            "end_reason": self.end_reason(current),
        }

"""Mission progress and end criterion, in both modes.

- Known victim count: the mission ends once N distinct victims have been signalled, or when no
  reachable unvisited rooms remain (the report then says how many are missing).
- Unknown victim count: the mission ends only when every reachable room has been scanned.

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
    expected_victims: int | None = None  # None = "unknown count" mode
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

    def _expected_found(self) -> bool:
        return self.expected_victims is not None and len(self.victims) >= self.expected_victims

    def is_complete(self, current: str) -> bool:
        return self._expected_found() or self.next_path(current) is None

    def end_reason(self, current: str) -> str:
        if self._expected_found():
            return "all_expected_victims_found"
        if self.next_path(current) is None:
            return "all_reachable_rooms_visited"
        return "not_finished"

    def summary(self, current: str) -> dict:
        missing = (
            max(self.expected_victims - len(self.victims), 0)
            if self.expected_victims is not None else None
        )
        return {
            "mode": "known_count" if self.expected_victims is not None else "unknown_count",
            "expected_victims": self.expected_victims,
            "victims_found": len(self.victims),
            "victims_missing": missing,
            "victims": [vars(v) for v in sorted(self.victims.values(), key=lambda v: v.t)],
            "rooms_visited": sorted(self.visited_rooms),
            "rooms_total": len(self.world.rooms),
            "route": self.route,
            "blocked_corridors": [list(e) for e in self.blocked_edges],
            "elapsed_s": round(self.elapsed(), 2),
            "end_reason": self.end_reason(current),
        }

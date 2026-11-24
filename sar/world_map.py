"""Arena map as a graph, with the absolute direction of every corridor.

Directions are what let the robot pick the right corridor at a node: knowing which way it is
facing (read from the QR code) and in which direction the next node lies, it computes the turn.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import yaml

HEADINGS = ("N", "E", "S", "W")
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


@dataclass
class Node:
    name: str
    type: str  # start | junction | room
    exits: dict[str, str]  # direction -> neighbour node


class WorldMap:
    def __init__(self, nodes: dict[str, Node], start: str, start_heading: str = "N"):
        self.nodes = nodes
        self.start = start
        self.start_heading = start_heading
        self.blocked: set[frozenset[str]] = set()
        self._validate()

    @classmethod
    def load(cls, path: str | Path) -> "WorldMap":
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        nodes = {
            name: Node(name, spec.get("type", "junction"), dict(spec.get("exits", {})))
            for name, spec in data["nodes"].items()
        }
        return cls(nodes, data["start"], data.get("start_heading", "N"))

    def _validate(self) -> None:
        if self.start not in self.nodes:
            raise ValueError(f"Start node {self.start!r} does not exist")
        if self.start_heading not in HEADINGS:
            raise ValueError(f"Invalid start heading {self.start_heading!r}")
        for node in self.nodes.values():
            for d, nb in node.exits.items():
                if d not in HEADINGS:
                    raise ValueError(f"{node.name}: invalid direction {d!r}")
                if nb not in self.nodes:
                    raise ValueError(f"{node.name}: neighbour {nb!r} does not exist")
                back = self.nodes[nb].exits.get(OPPOSITE[d])
                if back != node.name:
                    raise ValueError(
                        f"Asymmetric edge: {node.name} --{d}--> {nb}, "
                        f"but {nb} --{OPPOSITE[d]}--> {back}"
                    )

    @property
    def rooms(self) -> list[str]:
        return [n for n, node in self.nodes.items() if node.type == "room"]

    def neighbors(self, name: str) -> list[str]:
        return [
            nb for nb in self.nodes[name].exits.values()
            if frozenset((name, nb)) not in self.blocked
        ]

    def direction_to(self, a: str, b: str) -> str:
        for d, nb in self.nodes[a].exits.items():
            if nb == b:
                return d
        raise ValueError(f"{a} and {b} are not neighbours")

    def block_edge(self, a: str, b: str) -> None:
        """Blocked corridor: the edge is ignored by planning from now on."""
        self.blocked.add(frozenset((a, b)))

    def shortest_path(self, start: str, goal: str) -> list[str] | None:
        """BFS: list of nodes from start to goal (inclusive), or None if unreachable."""
        parents: dict[str, str | None] = {start: None}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            if cur == goal:
                path = [cur]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                return path[::-1]
            for nb in self.neighbors(cur):
                if nb not in parents:
                    parents[nb] = cur
                    queue.append(nb)
        return None

    def nearest_unvisited_room(self, start: str, visited: set[str]) -> list[str] | None:
        """Path to the closest unvisited room (in number of corridors).

        Ties are broken alphabetically so runs are reproducible.
        """
        best: list[str] | None = None
        for room in sorted(self.rooms):
            if room in visited:
                continue
            path = self.shortest_path(start, room)
            if path is not None and (best is None or len(path) < len(best)):
                best = path
        return best


def turn_angle(heading: str, target: str) -> int:
    """Degrees to turn from `heading` to `target`: 0, 90 (right), -90 (left) or 180."""
    diff = (HEADINGS.index(target) - HEADINGS.index(heading)) % 4
    return {0: 0, 1: 90, 2: 180, 3: -90}[diff]

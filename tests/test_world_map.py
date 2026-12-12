import pytest

from sar.config import ROOT
from sar.world_map import Node, WorldMap, turn_angle


@pytest.fixture
def world() -> WorldMap:
    return WorldMap.load(ROOT / "maps" / "arena.yaml")


def test_arena_map_loads(world):
    assert world.start == "S"
    assert sorted(world.rooms) == ["A", "B", "C"]


def test_shortest_path(world):
    assert world.shortest_path("S", "C") == ["S", "I1", "C"]
    assert world.shortest_path("A", "B") == ["A", "I1", "B"]
    assert world.shortest_path("A", "A") == ["A"]


def test_nearest_unvisited_room_breaks_ties_alphabetically(world):
    assert world.nearest_unvisited_room("S", set()) == ["S", "I1", "A"]
    assert world.nearest_unvisited_room("A", {"A"}) == ["A", "I1", "B"]
    assert world.nearest_unvisited_room("B", {"A", "B"}) == ["B", "I1", "C"]
    assert world.nearest_unvisited_room("C", {"A", "B", "C"}) is None


def test_blocked_corridor_replans(world):
    world.block_edge("I1", "A")
    assert world.shortest_path("S", "A") is None
    assert world.nearest_unvisited_room("S", set()) == ["S", "I1", "B"]
    assert world.nearest_unvisited_room("S", {"B", "C"}) is None


def test_direction_to(world):
    assert world.direction_to("I1", "A") == "N"
    assert world.direction_to("A", "I1") == "S"


def test_asymmetric_edge_is_rejected():
    nodes = {
        "X": Node("X", "start", {"E": "Y"}),
        "Y": Node("Y", "room", {"N": "X"}),
    }
    with pytest.raises(ValueError, match="Asymmetric"):
        WorldMap(nodes, "X")


@pytest.mark.parametrize(
    "heading,target,expected",
    [("N", "N", 0), ("N", "E", 90), ("N", "W", -90), ("N", "S", 180), ("W", "N", 90), ("E", "N", -90)],
)
def test_turn_angle(heading, target, expected):
    assert turn_angle(heading, target) == expected

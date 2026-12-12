import pytest

from sar.config import ROOT
from sar.mission import MissionProgress
from sar.world_map import WorldMap


@pytest.fixture
def world() -> WorldMap:
    return WorldMap.load(ROOT / "maps" / "arena.yaml")


def test_same_victim_is_signalled_once(world):
    m = MissionProgress(world)
    assert m.register_victim(101, "B") is True
    assert m.register_victim(101, "B") is False
    assert m.victims[101].node == "B"


def test_mission_ends_only_after_all_rooms(world):
    m = MissionProgress(world)
    m.register_victim(100, "A")
    m.register_victim(101, "B")
    for room in ["A", "B", "C"]:
        m.room_scanned(room)
    assert not m.is_complete("C")
    m.room_scanned("D")
    assert m.is_complete("D")
    assert m.summary("D")["end_reason"] == "all_reachable_rooms_visited"


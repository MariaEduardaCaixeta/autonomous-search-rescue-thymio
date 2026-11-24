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


def test_unknown_count_ends_only_after_all_rooms(world):
    m = MissionProgress(world)
    m.register_victim(100, "A")
    m.register_victim(101, "B")
    for room in ["A", "B", "C"]:
        m.room_scanned(room)
    assert not m.is_complete("C")
    m.room_scanned("D")
    assert m.is_complete("D")
    assert m.summary("D")["end_reason"] == "all_reachable_rooms_visited"
    assert m.summary("D")["victims_missing"] is None


def test_known_count_ends_when_all_victims_found(world):
    m = MissionProgress(world, expected_victims=2)
    m.room_scanned("A")
    m.register_victim(100, "A")
    assert not m.is_complete("A")
    m.room_scanned("B")
    m.register_victim(101, "B")
    assert m.is_complete("B")  # rooms C and D are skipped
    s = m.summary("B")
    assert s["end_reason"] == "all_expected_victims_found"
    assert s["victims_missing"] == 0


def test_known_count_reports_missing_victims(world):
    m = MissionProgress(world, expected_victims=3)
    m.register_victim(100, "C")
    for room in world.rooms:
        m.room_scanned(room)
    assert m.is_complete("D")
    s = m.summary("D")
    assert s["end_reason"] == "all_reachable_rooms_visited"
    assert s["victims_missing"] == 2

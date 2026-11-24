from types import SimpleNamespace

from sar.config import load_config
from sar.main import parse_truth, run_sim
from sar.report import build_report


def test_parse_truth():
    assert parse_truth("red_suit:B, silver_robot:C") == {"victims": {"red_suit": "B", "silver_robot": "C"}}
    assert parse_truth(None) is None
    assert parse_truth("broken") == {"victims": {}}


def test_sim_entry_point_with_example_scenario():
    args = SimpleNamespace(scenario="scenarios/sim_example.yaml", victims=None, max_time=900.0)
    controller, truth = run_sim(load_config(), args)
    report = build_report(controller, truth)
    assert report["summary"]["end_reason"] == "all_reachable_rooms_visited"
    assert report["metrics"]["recognition"]["recall"] == 1.0
    assert report["metrics"]["end_declared_correctly"] is True

"""Mission report: JSON with everything (for analysis) and a Markdown summary (for the report).

Metrics from the proposal: victims found, recognition correctness (when ground truth is known,
e.g. in the simulator or from a scenario file), total time, distance travelled, collisions
(emergency stops), and whether the end was declared at the right moment.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .controller import MissionController


def build_report(controller: MissionController, ground_truth: dict | None = None,
                 extra: dict | None = None) -> dict:
    """`ground_truth`: optional {"victims": {name_or_id: room}} to score the run."""
    progress = controller.progress
    summary = progress.summary(controller.node)
    summary["end_reason"] = controller.end_reason or summary["end_reason"]
    summary["elapsed_s"] = round(controller.t, 2)
    metrics = {
        "time_s": round(controller.t, 2),
        "distance_cm": round(controller.odom.distance, 1),
        "collisions": controller.collisions,
        "victims_found": len(progress.victims),
        "time_to_each_victim_s": [v.t for v in sorted(progress.victims.values(), key=lambda v: v.t)],
        "rooms_visited": len(progress.visited_rooms),
        "rooms_total": len(progress.world.rooms),
        "state_time_s": {k: round(v, 1) for k, v in sorted(controller.state_time.items())},
    }
    if ground_truth and "victims" in ground_truth:
        truth: dict[str, str] = {str(k): v for k, v in ground_truth["victims"].items()}
        found = {(v.name or str(v.victim_id)): v.node for v in progress.victims.values()}
        correct = sorted(k for k, room in found.items() if truth.get(k) == room)
        wrong_room = sorted(k for k, room in found.items() if k in truth and truth[k] != room)
        false_pos = sorted(k for k in found if k not in truth)
        missed = sorted(k for k in truth if k not in found)
        metrics["recognition"] = {
            "correct": correct,
            "wrong_room": wrong_room,
            "false_positives": false_pos,
            "missed": missed,
            "precision": round(len(correct) / len(found), 3) if found else None,
            "recall": round(len(correct) / len(truth), 3) if truth else None,
        }
        expected = progress.expected_victims
        if expected is not None:
            right_end = summary["end_reason"] == "all_expected_victims_found" and len(correct) >= expected
        else:
            right_end = summary["end_reason"] == "all_reachable_rooms_visited"
        metrics["end_declared_correctly"] = right_end
    report = {
        "summary": summary,
        "metrics": metrics,
        "events": [asdict(e) for e in controller.events],
    }
    if extra:
        report.update(extra)
    return report


def _fmt_victims(summary: dict) -> str:
    if not summary["victims"]:
        return "_No victims found._\n"
    lines = ["| # | Victim | Room | Time (s) |", "| --- | --- | --- | --- |"]
    for i, v in enumerate(summary["victims"], 1):
        lines.append(f"| {i} | {v['name'] or v['victim_id']} | {v['node']} | {v['t']:.1f} |")
    return "\n".join(lines) + "\n"


def to_markdown(report: dict) -> str:
    s = report["summary"]
    m = report["metrics"]
    mode = (f"known count ({s['expected_victims']} victims)" if s["mode"] == "known_count"
            else "unknown count (scan every room)")
    out = [
        "# Mission report",
        "",
        f"- **Mode:** {mode}",
        f"- **End:** `{s['end_reason']}`" + (f" at {s['elapsed_s']:.1f} s" if s.get("elapsed_s") is not None else ""),
        f"- **Victims found:** {s['victims_found']}"
        + (f" (missing: {s['victims_missing']})" if s.get("victims_missing") else ""),
        f"- **Rooms visited:** {', '.join(s['rooms_visited']) or 'none'} ({len(s['rooms_visited'])}/{s['rooms_total']})",
        f"- **Route:** {' → '.join(s['route'])}",
        f"- **Distance:** {m['distance_cm'] / 100:.2f} m (odometry)",
        f"- **Collisions (emergency stops):** {m['collisions']}",
    ]
    if s.get("blocked_corridors"):
        out.append("- **Blocked corridors:** " + ", ".join(f"{a}–{b}" for a, b in s["blocked_corridors"]))
    out += ["", "## Victims", "", _fmt_victims(s)]
    if "recognition" in m:
        r = m["recognition"]
        out += [
            "## Recognition (against ground truth)",
            "",
            f"- Correct: {', '.join(r['correct']) or 'none'}",
            f"- Wrong room: {', '.join(r['wrong_room']) or 'none'}",
            f"- False positives: {', '.join(r['false_positives']) or 'none'}",
            f"- Missed: {', '.join(r['missed']) or 'none'}",
            f"- Precision: {r['precision']} · Recall: {r['recall']}",
            f"- End declared correctly: {'yes' if m.get('end_declared_correctly') else 'no'}",
            "",
        ]
    out += ["## Time per state", "", "| State | Time (s) |", "| --- | --- |"]
    out += [f"| {k} | {v} |" for k, v in m["state_time_s"].items()]
    out.append("")
    return "\n".join(out)


def write_report(report: dict, out_dir: str | Path = "runs") -> Path:
    """Write runs/<timestamp>/report.json and report.md; returns the run directory."""
    run_dir = Path(out_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (run_dir / "report.md").write_text(to_markdown(report), encoding="utf-8")
    return run_dir

"""Matched prefix arithmetic, repeat uncertainty and explicit insufficient evidence."""

import statistics
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.report import read_events


def compare_attempts(root: Path, attempts: list[dict[str, Any]]) -> dict[str, Any]:
    cases = [a for a in attempts if a["phase"] == "comparison"]
    complete = [
        a
        for a in cases
        if a["status"] == "COMPLETED" and a.get("report", {}).get("status") == "COMPLETED"
    ]
    horizon = min((a["seconds"] for a in complete), default=None)
    cost_rows: list[dict[str, Any]] = []
    reference: list[tuple[str, str]] | None = None
    integrity = True
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in complete:
        events = read_events(root / case["path"] / "events.jsonl")
        trace = [(e["key"], e["content"]) for e in events if e["event"] == "delivered"]
        if reference is None:
            reference = trace
        integrity &= trace == reference and case["report"]["accounting_reconciled"]
        finish = case["started_monotonic"] + (horizon or 0)
        updates = [e for e in events if e["event"] == "update" and e["monotonic"] <= finish]
        targets = updates[-1]["targets"] if updates else 0
        cost_rows.append(
            {
                "condition": case["condition"],
                "repeat": case["repeat"],
                "allocation_seconds": horizon,
                "targets": targets,
                "targets_per_minute": 60 * targets / horizon if horizon else None,
            }
        )
        grouped.setdefault(case["condition"], []).append(case["report"])
    by_pass: dict[str, Any] = {}
    for reuse in ("1", "2", "4"):
        summaries: dict[str, Any] = {}
        for condition, reports in grouped.items():
            points = [
                r["matched_workload"][reuse] for r in reports if reuse in r["matched_workload"]
            ]
            values = [p["seconds_per_target"] for p in points]
            if values:
                summaries[condition] = {
                    "n": len(values),
                    "minimum": min(values),
                    "maximum": max(values),
                    "median": statistics.median(values),
                }
        enough = len(summaries) == 7 and all(s["n"] >= 3 for s in summaries.values())
        winner = min(summaries, key=lambda k: summaries[k]["median"]) if summaries else None
        separated = winner is not None and all(
            summaries[winner]["maximum"] < value["minimum"]
            for name, value in summaries.items()
            if name != winner
        )
        by_pass[reuse] = {
            "seconds_per_target": summaries,
            "recommendation": winner
            if enough and separated and integrity
            else "INSUFFICIENT_EVIDENCE",
        }
    return {
        "matched_total_cost": cost_rows,
        "equal_budget_seconds": horizon,
        "matched_workload": by_pass,
        "cross_mode_identity": integrity if complete else None,
        "recommendation": "CONDITIONAL_RESULTS"
        if any(v["recommendation"] != "INSUFFICIENT_EVIDENCE" for v in by_pass.values())
        else "INSUFFICIENT_EVIDENCE",
        "uncertainty_rule": "At least 3 repeats for all 7 conditions; winning range must "
        "not overlap any competing range. Descriptive, not a significance test.",
        "break_even": "Inspect cumulative cost at 1, 2 and 4 passes; crossings between "
        "these points and beyond four passes are not measured.",
    }

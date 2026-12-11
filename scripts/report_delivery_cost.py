"""Price audited delivery measurements without allocating hardware or claiming billing."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from audit_delivery_packet import audit


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive(value: object, *, zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("prices and measurements must be numbers")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if zero else number <= 0):
        raise ValueError("prices and measurements must be finite and positive")
    return number


def _range(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "minimum": min(values),
        "median": statistics.median(values),
        "maximum": max(values),
    }


def report_cost(packet: Path, pricing_path: Path) -> dict[str, Any]:
    """Apply declared whole-host prices to observed allocation and prefix times.

    Storage uses sampled full-case peaks, or labeled legacy task-store-only peaks.
    Experiment storage uses the supervisor's aggregate retained-packet peak.
    Both are estimates, not an integral of occupancy or a provider invoice.
    """
    if not __debug__:
        raise ValueError("run without -O: the packet auditor uses assertions")
    audited = audit(packet)
    report, pricing = _read(packet / "report.json"), _read(pricing_path)
    if set(pricing) != {
        "currency",
        "allocation_cost_per_hour",
        "storage_cost_per_gib_hour",
        "rate_source",
    }:
        raise ValueError(
            "pricing requires currency, whole allocation rate, storage rate and source"
        )
    for key in ("currency", "rate_source"):
        if not isinstance(pricing[key], str) or not pricing[key].strip():
            raise ValueError(f"pricing {key} must be nonempty")
    allocation = _positive(pricing["allocation_cost_per_hour"]) / 3600
    storage = _positive(pricing["storage_cost_per_gib_hour"], zero=True) / 3600 / 2**30
    attempts = report["attempts"]
    cases = [a for a in attempts if a["phase"] == "comparison"]
    if not cases or len({(a["condition"], a["repeat"]) for a in cases}) != len(cases):
        raise ValueError("nonempty, distinct condition/repeat measurements required")
    measured: dict[str, dict[str, list[float]]] = {str(n): {} for n in (1, 2, 4)}
    rows: list[dict[str, Any]] = []
    expected_targets: dict[str, int] = {}
    for case in cases:
        if case["status"] != "COMPLETED" or case["report"]["status"] != "COMPLETED":
            raise ValueError("comparison cases must be completed")
        events = [
            json.loads(line)
            for line in (packet / case["path"] / "events.jsonl").read_text().splitlines()
        ]
        start = _positive(case["started_monotonic"])
        seconds = _positive(case["seconds"])
        starts = [e for e in events if e["event"] == "case_started"]
        if len(starts) != 1:
            raise ValueError("exactly one case start required")
        startup = starts[0]["monotonic"] - start
        if not 0 <= startup <= seconds:
            raise ValueError("invalid startup timing")
        full_case_peak = case["report"].get("peak_case_storage_bytes")
        peak = _positive(
            full_case_peak if full_case_peak is not None else case["report"]["peak_storage_bytes"],
            zero=True,
        )
        storage_scope = "sampled_full_case" if full_case_peak is not None else "task_store_only"
        rate = allocation + storage * peak
        updates = [e for e in events if e["event"] == "update"]
        passes = [e for e in events if e["event"] == "pass_complete"]
        delivered = [e for e in events if e["event"] == "delivered"]
        batch = _read(packet / case["path"] / "case.json").get("batch_datasets", 1)
        timestamps = [e["monotonic"] for e in updates]
        if timestamps != sorted(timestamps) or any(
            not math.isfinite(t) or not start <= t <= start + seconds for t in timestamps
        ):
            raise ValueError("invalid update timeline")
        for reuse in ("1", "2", "4"):
            point = case["report"]["matched_workload"][reuse]
            raw = [e for e in passes if str(e["pass_number"]) == reuse]
            if len(raw) != 1:
                raise ValueError("missing or duplicate raw pass completion")
            elapsed = _positive(point["seconds"])
            targets = point["targets"]
            if (
                not math.isclose(elapsed, raw[0]["seconds"] + startup)
                or not 0 < elapsed <= seconds
                or type(targets) is not int
                or targets <= 0
                or targets != raw[0]["targets"]
                or point["exposures"] != raw[0]["exposures"]
            ):
                raise ValueError("pass summary disagrees with raw timing/accounting")
            exposures = int(reuse) * len(delivered) // 4
            if (
                point["exposures"] != exposures
                or targets != sum(e["targets"] for e in delivered[:exposures])
                or updates[exposures // batch - 1]["monotonic"] > start + elapsed + 1e-6
            ):
                raise ValueError(
                    "pass prefix disagrees with delivered inputs or optimizer timeline"
                )
            if targets != expected_targets.setdefault(reuse, targets):
                raise ValueError("matched workload differs across conditions")
            measured[reuse].setdefault(case["condition"], []).append(elapsed * rate / targets)
        rows.append(
            {
                "condition": case["condition"],
                "repeat": case["repeat"],
                "rate": rate,
                "storage_scope": storage_scope,
                "seconds": seconds,
                "start": start,
                "updates": updates,
            }
        )
    budget = min(row["rate"] * row["seconds"] for row in rows)
    prefixes: list[dict[str, Any]] = []
    for row in rows:
        horizon = budget / row["rate"]
        completed = [e for e in row["updates"] if e["monotonic"] <= row["start"] + horizon]
        prefixes.append(
            {
                "condition": row["condition"],
                "repeat": row["repeat"],
                "allocation_seconds": horizon,
                "storage_scope": row["storage_scope"],
                "targets": completed[-1]["targets"] if completed else 0,
            }
        )
    summaries = {
        reuse: {name: {"cost_per_target": _range(values)} for name, values in groups.items()}
        for reuse, groups in measured.items()
    }
    reuse_results = {}
    for name in measured["1"]:
        if name == "stream" or "stream" not in measured["1"]:
            continue
        cheaper: list[int] = []
        separated: list[int] = []
        for reuse in ("1", "2", "4"):
            candidate, baseline = measured[reuse][name], measured[reuse]["stream"]
            if statistics.median(candidate) < statistics.median(baseline):
                cheaper.append(int(reuse))
            if min(len(candidate), len(baseline)) >= 3 and max(candidate) < min(baseline):
                separated.append(int(reuse))
        reuse_results[name] = {
            "cheaper_than_stream_at_passes": cheaper,
            "separated_at_passes": separated,
            "recommendation": "OBSERVED_SEPARATION" if separated else "INSUFFICIENT_EVIDENCE",
        }
    elapsed = _positive(report["seconds"])
    attempt_seconds = sum(_positive(a["seconds"], zero=True) for a in attempts)
    if attempt_seconds > elapsed + 1e-6:
        raise ValueError("attempt durations exceed the experiment wall time")
    peak = max(_positive(a["peak_storage_bytes"], zero=True) for a in attempts)
    total_rate = allocation + storage * peak
    overhead = sum(a["seconds"] for a in attempts if a["phase"] != "comparison")
    entries = [
        {"path": str(p.relative_to(packet)), "sha256": _sha(p)}
        for p in sorted(packet.rglob("*"))
        if p.is_file()
    ]
    packet_hash = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {
        "status": "PRICED_MEASUREMENTS_NOT_BILLING",
        "currency": pricing["currency"],
        "strategy_cost_scope": "whole-host allocation plus per-case labeled storage scope",
        "pricing": pricing,
        "pricing_sha256": _sha(pricing_path),
        "audit": audited,
        "packet_sha256": packet_hash,
        "packet_files": entries,
        "matched_workload": summaries,
        "matched_budget": {"budget": budget, "cases": prefixes},
        "observed_reuse": reuse_results,
        "experiment": {
            "seconds": elapsed,
            "peak_retained_storage_bytes": peak,
            "total_cost": elapsed * total_rate,
            "noncomparison_attempt_cost": overhead * total_rate,
            "unattributed_wall_cost": max(0, elapsed - attempt_seconds) * total_rate,
            "attempts": [
                {
                    "phase": a["phase"],
                    "condition": a.get("condition"),
                    "repeat": a.get("repeat"),
                    "status": a["status"],
                    "seconds": a["seconds"],
                    "cost": a["seconds"] * total_rate,
                }
                for a in attempts
            ],
        },
        "limitations": [
            "Declared prices applied to measured times; not settled billing or spending authority.",
            "Whole measured-host allocation rate includes CPU/GPU; do not add CPU seconds again.",
            "Legacy task_store_only excludes checkpoints/logs/staging; inspect storage_scope.",
            "Selected storage peak is charged throughout each prefix, not integrated occupancy.",
            "Experiment storage uses a sampled aggregate peak; transient spikes may be missed.",
            "Overhead includes pilot, failed attempts, recovery and unassigned wall time.",
            "Pass prefixes exclude later final checkpoint/teardown; total attempts charge them.",
            "Experiment retained-packet storage is separate from case strategy storage.",
            "Only observed 1/2/4-pass points; no interpolated break-even or extrapolated reuse.",
            "Three repeats and nonoverlapping ranges are descriptive, not a significance test.",
            "Excludes transfers, rounding, external retention and retries outside this packet.",
            "No cold-OS-disk claim, GPU occupancy claim or production startup GB recommendation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--pricing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.packet.resolve()):
        parser.error("write to a new file outside the immutable packet")
    result = report_cost(args.packet, args.pricing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['status']}: {args.out}")


if __name__ == "__main__":
    main()

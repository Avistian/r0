"""Reconcile retained events without replacing missing measurements with estimates."""

import json
from pathlib import Path
from typing import Any


def read_events(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A killed writer can leave one partial trailing event; it is not evidence.
                records.append({"event": "incomplete_event", "raw": line})
    return records


def reconcile(
    delivered: list[dict[str, Any]], consumed: list[dict[str, Any]], updates: list[dict[str, Any]]
) -> bool:
    if len(delivered) != len(consumed):
        return False
    targets = cursor = 0
    try:
        for step, update in enumerate(updates, 1):
            width = len(update["task_ids"])
            if not width or cursor + width > len(delivered):
                return False
            batch = delivered[cursor : cursor + width]
            for i, given in enumerate(batch, cursor):
                used = consumed[i]
                if any(
                    given[key] != used[key] for key in ("key", "task_id", "exposure", "targets")
                ):
                    return False
                if given["exposure"] != i:
                    return False
                targets += given["targets"]
            if (
                update["step"] != step
                or update["task_ids"] != [given["episode_id"] for given in batch]
                or update["targets"] != targets
            ):
                return False
            cursor += width
    except (KeyError, TypeError):
        return False
    return cursor == len(delivered)


def summarize_case(out: Path) -> dict[str, Any]:
    events = read_events(out / "events.jsonl")
    consumed = [e for e in events if e["event"] == "consumed"]
    updates = [e for e in events if e["event"] == "update"]
    starts = [e for e in events if e["event"] == "case_started"]
    ends = [e for e in events if e["event"] == "case_finished"]
    accepted = [e for e in events if e["event"] == "accepted"]
    delivered = [e for e in events if e["event"] == "delivered"]
    seconds = ends[-1]["seconds"] if ends else None
    targets = sum(e["targets"] for e in consumed)
    checkpoints = {
        str(e["pass_number"]): {
            "seconds": e["seconds"],
            "targets": e["targets"],
            "exposures": e["exposures"],
            "seconds_per_target": e["seconds"] / e["targets"],
        }
        for e in events
        if e["event"] == "pass_complete"
    }
    ids: dict[str, str] = {}
    integrity = True
    for event in delivered:
        previous = ids.setdefault(event["key"], event["content"])
        integrity &= previous == event["content"]
    counts = {
        name: sum(e["event"] == name for e in events)
        for name in (
            "proposed",
            "accepted",
            "rejected",
            "queued",
            "delivered",
            "consumed",
            "unconsumed",
            "evicted",
            "cache_refused",
            "serialization_refused",
        )
    }
    return {
        "status": ends[-1]["status"] if ends else "INCOMPLETE",
        "manifest": starts[0]["manifest"] if starts else None,
        "exposures": len(consumed),
        "distinct_tasks": len({e["task_id"] for e in consumed}),
        "consumed_targets": targets,
        "generated": len(accepted),
        "counts": counts,
        "identity_integrity": integrity,
        "accounting_reconciled": reconcile(delivered, consumed, updates),
        "seconds": seconds,
        "targets_per_allocation_minute": 60 * targets / seconds if seconds else None,
        "generation_timing_status": (
            "COMPLETE"
            if counts["proposed"] == counts["accepted"] + counts["rejected"]
            else "PARTIAL"
        ),
        "generation_cpu_seconds": sum(
            e["cpu_seconds"] for e in events if e["event"] in ("accepted", "rejected")
        ),
        "generation_wall_work_seconds": sum(
            e["seconds"] for e in events if e["event"] in ("accepted", "rejected")
        ),
        "data_wait_seconds": sum(
            e["wait_seconds"] for e in events if e["event"] == "batch_consumed"
        )
        if any(e["event"] == "batch_consumed" for e in events)
        else sum(e["wait_seconds"] for e in delivered),
        "learner_device_seconds": (
            sum(e["device_seconds"] for e in updates)
            if updates and all(e["device_seconds"] is not None for e in updates)
            else None
        ),
        "serialization_seconds": sum(e["seconds"] for e in events if e["event"] == "written"),
        "read_seconds": sum(e["seconds"] for e in events if e["event"] == "read"),
        "peak_storage_bytes": max((e.get("storage_bytes", 0) for e in events), default=0),
        "peak_host_bytes": max((e.get("host_bytes", 0) for e in events), default=0),
        "peak_gpu_bytes": max((e.get("gpu_bytes", 0) for e in events), default=0),
        "matched_workload": checkpoints,
        "shape_trace": [
            {k: e[k] for k in ("exposure", "stratum", "rows", "features", "context", "targets")}
            for e in delivered
        ],
        "limitations": [
            "Device timing is a CUDA event span, not kernel occupancy.",
            "Cold means empty application cache; OS page cache is not flushed.",
            "No downstream-benefit or 100M-task readiness claim.",
        ],
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.replace(path)

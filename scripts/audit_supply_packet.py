"""Independently check sustained-supply raw accounting, identity and timing arithmetic."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def audit(root: Path) -> dict[str, Any]:
    report = json.loads((root / "report.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    expected = {(name, i) for name, _ in plan["conditions"] for i in range(plan["repetitions"])}
    assert report["status"] == "COMPLETED", "campaign incomplete"
    attempts = report["attempts"]
    assert {(a["condition"], a["repeat"]) for a in attempts} == expected
    assert len(attempts) == len(expected)
    identities: dict[int, tuple[str, str]] = {}
    measured_total = 0
    for attempt in attempts:
        out = root / attempt["path"]
        supervision = json.loads((out / "supervision.json").read_text())
        assert supervision["status"] == "COMPLETED"
        assert supervision["returncode"] == 0
        events = [
            json.loads(line) for line in (out / "supply-events.jsonl").read_text().splitlines()
        ]
        updates = [e for e in events if e["event"] == "supply_update"]
        given = [e for e in events if e["event"] == "delivered"]
        generated = {e["index"]: e for e in events if e["event"] == "generated"}
        mode = attempt["settings"]["mode"]
        if mode == "stream":
            inflight: set[int] = set()
            for event in events:
                if event["event"] == "queued":
                    assert event["index"] not in inflight
                    inflight.add(event["index"])
                    assert len(inflight) <= attempt["settings"]["prefetch"]
                elif event["event"] == "acknowledged":
                    inflight.remove(event["index"])
        warmup = next(e["seconds"] for e in events if e["event"] == "warmup_finished")
        assert warmup >= plan["warmup_seconds"]
        assert len(updates) == len(given)
        assert updates
        for i, (g, u) in enumerate(zip(given, updates, strict=True)):
            assert g["index"] == i
            assert u["step"] == i + 1
            assert u["task_ids"] == [g["episode_id"]]
            assert u["targets"] == g["targets"]
            index = (
                i
                if mode == "stream"
                else i % len(json.loads((root / "manifest.json").read_text())["tasks"])
            )
            item = generated[index]
            assert item["key"] == g["key"]
            pair = (item["key"], item["content"])
            assert identities.setdefault(index, pair) == pair, "task differs across workers/repeats"
        if mode == "stream":
            assert len({g["key"] for g in given}) == len(given)
            assert (
                max(e["inflight"] for e in events if e["event"] == "queued")
                <= attempt["settings"]["prefetch"]
            )
        measured = [u for u in updates if u["phase"] == "measure"]
        start = next(e["started"] for e in events if e["event"] == "measurement_started")
        end = next(e["finished"] for e in events if e["event"] == "measurement_finished")
        assert measured
        assert all(start <= u["ready"] <= u["finished"] <= end for u in measured)
        duration, targets = end - start, sum(u["targets"] for u in measured)
        assert duration >= plan["measure_seconds"]
        assert len(measured) >= plan["min_updates"]
        assert len(updates) > len(measured)
        if mode == "resident":
            assert all(e["finished"] < start for e in generated.values())
        summary = attempt["report"]
        assert summary["measured_updates"] == len(measured)
        assert summary["measured_targets"] == targets
        assert math.isclose(summary["targets_per_second"], targets / duration)
        assert math.isclose(
            summary["data_wait_fraction"], sum(u["wait"] for u in measured) / duration
        )
        measured_total += targets
    return {
        "status": "PASS",
        "attempts": len(attempts),
        "measured_targets": measured_total,
        "distinct_generation_indices_checked": len(identities),
        "report_sha256": hashlib.sha256((root / "report.json").read_bytes()).hexdigest(),
        "scope": "raw task identities across workers/repeats, queue bounds, warmup exclusion, "
        "counts and throughput arithmetic",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.packet), indent=2), flush=True)

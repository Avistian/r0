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
    attempts = [a for a in report["attempts"] if a["phase"] == "comparison"]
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
        batch_size = attempt["settings"]["batch_size"]
        source_config = next(e for e in events if e["event"] == "supply_started")
        if mode == "stream":
            inflight: set[int] = set()
            for event in events:
                if event["event"] == "queued":
                    assert event["index"] not in inflight
                    inflight.add(event["index"])
                    assert len(inflight) <= attempt["settings"]["prefetch"] * batch_size
                elif event["event"] == "acknowledged":
                    inflight.remove(event["index"])
        warmup = next(e["seconds"] for e in events if e["event"] == "warmup_finished")
        assert warmup >= plan["warmup_seconds"]
        assert len(updates) * batch_size == len(given)
        assert updates
        assert not source_config.get("instrumented", False)
        for i, g in enumerate(given):
            assert g["index"] == i
            index = i if mode == "stream" else i % source_config["resident_pool_size"]
            item = generated[index]
            assert item["key"] == g["key"]
            pair = (item["key"], item["content"])
            assert identities.setdefault(index, pair) == pair, "task differs across workers/repeats"
        for i, u in enumerate(updates):
            batch = given[i * batch_size : (i + 1) * batch_size]
            assert u["step"] == i + 1
            assert u["datasets"] == len(batch)
            assert u["task_ids"] == [g["episode_id"] for g in batch]
            assert u["targets"] == sum(g["targets"] for g in batch)
        if mode == "stream":
            assert len({g["key"] for g in given}) == len(given)
            assert (
                max(e["inflight"] for e in events if e["event"] == "queued")
                <= attempt["settings"]["prefetch"] * batch_size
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
        produced = sum(
            g["targets"]
            for g in generated.values()
            if start <= g.get("received", g["finished"]) <= end
        )
        summary = attempt["report"]
        assert summary["produced_targets_during_measurement"] == produced
        assert math.isclose(summary["production_to_consumption_ratio"], produced / targets)
        assert summary["measured_datasets"] == len(measured) * batch_size
        assert summary["measured_updates"] == len(measured)
        assert summary["measured_targets"] == targets
        assert math.isclose(summary["targets_per_second"], targets / duration)
        assert math.isclose(
            summary["data_wait_fraction"], sum(u["wait"] for u in measured) / duration
        )
        if "pipeline_profile" in summary:
            stages = summary["pipeline_profile"]
            assert all(value >= 0 for value in stages.values())
            assert math.isclose(sum(stages.values()), duration, abs_tol=1e-6)
            if mode == "stream":
                cohort = [
                    generated[g["index"]]
                    for u in measured
                    for g in given[(u["step"] - 1) * batch_size : u["step"] * batch_size]
                ]
                profiles = summary["generator_profile"]["strata"]
                assert sum(row["datasets"] for row in profiles.values()) == len(cohort)
                for name, row in profiles.items():
                    members = [g for g in cohort if g["stratum"] == name]
                    assert row["datasets"] == len(members)
                    for key in (
                        "generation_seconds",
                        "validation_seconds",
                        "hash_seconds",
                        "serialization_seconds",
                        "cpu_seconds",
                    ):
                        assert math.isclose(row[key], sum(g[key] for g in members))
                if attempt["settings"].get("backend") == "processes":
                    assert all(
                        g["pid"] != source_config["trainer_pid"] and g["numerical_threads"] == 1
                        for g in generated.values()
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

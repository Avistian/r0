"""Independent stdlib arithmetic/receipt audit of a completed issue-33 packet."""

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path


def audit(root: Path) -> dict[str, object]:
    report = json.loads((root / "report.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert report["status"] == "COMPLETED", "packet incomplete"
    expected_exposures = 4 * len(manifest["tasks"])
    reference = None
    targets = archives = cases = 0
    cost = {(row["condition"], row["repeat"]): row for row in report["matched_total_cost"]}
    for attempt in report["attempts"]:
        if attempt["phase"] != "comparison":
            continue
        path = root / attempt["path"]
        events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
        delivered = [e for e in events if e["event"] == "delivered"]
        consumed = [e for e in events if e["event"] == "consumed"]
        updates = [e for e in events if e["event"] == "update"]
        assert len(delivered) == len(consumed) == len(updates) == expected_exposures
        trace = [(e["key"], e["content"]) for e in delivered]
        reference = trace if reference is None else reference
        assert trace == reference, "delivery conditions changed task contents/order"
        total = 0
        for i, (given, used, update) in enumerate(zip(delivered, consumed, updates, strict=True)):
            assert given["exposure"] == used["exposure"] == i
            assert given["task_id"] == used["task_id"]
            assert given["targets"] == used["targets"]
            assert given["context"] + given["targets"] == given["rows"]
            total += used["targets"]
            assert update["targets"] == total
            assert update["step"] == i + 1
            assert update["task_ids"] == [given["episode_id"]]
        assert total == attempt["report"]["consumed_targets"]
        assert math.isclose(
            attempt["report"]["targets_per_allocation_minute"], 60 * total / attempt["seconds"]
        )
        row = cost[attempt["condition"], attempt["repeat"]]
        cutoff = attempt["started_monotonic"] + row["allocation_seconds"]
        completed = [e for e in updates if e["monotonic"] <= cutoff]
        assert row["targets"] == (completed[-1]["targets"] if completed else 0)
        for archive in (path / "tasks").glob("*.zip"):
            receipt = json.loads(archive.with_suffix(".json").read_text())
            assert archive.stat().st_size == receipt["size_bytes"]
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt["sha256"]
            with zipfile.ZipFile(archive) as handle:
                assert handle.testzip() is None
            archives += 1
        cases += 1
        targets += total
    recovery_attempt = next(a for a in report["attempts"] if a["phase"] == "recovery")
    recovery_root = root / recovery_attempt["path"]
    recovery = json.loads((recovery_root / "recovery.json").read_text())
    budget = json.loads((recovery_root / "budget.json").read_text())
    assert recovery["status"] == "PASS"
    assert budget["updates"] == recovery["physical_optimizer_updates"]
    assert recovery["physical_restart_updates"] == recovery["logical_restart_updates"] + 1
    environment = json.loads((root / "environment.json").read_text())
    return {
        "git_head": environment["revision"],
        "report_sha256": hashlib.sha256((root / "report.json").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "source_patch_sha256": hashlib.sha256((root / "source.patch").read_bytes()).hexdigest(),
        "status": "PASS",
        "comparison_cases": cases,
        "consumed_targets": targets,
        "retained_archives_checked": archives,
        "hosted_gpu": report["hosted_execution"],
        "scope": (
            "raw event arithmetic, cross-mode content/order, archive receipts and rollback counts"
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    print(json.dumps(audit(parser.parse_args().packet), indent=2))

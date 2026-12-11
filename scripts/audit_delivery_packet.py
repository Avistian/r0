"""Independent stdlib arithmetic/receipt audit of a completed issue-33 packet."""

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path


def audit(root: Path) -> dict[str, object]:
    if not __debug__:
        raise RuntimeError("packet audit requires Python assertions enabled; do not use -O")
    report = json.loads((root / "report.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert report["status"] == "COMPLETED", "packet incomplete"
    environment = json.loads((root / "environment.json").read_text())
    repetitions = environment["repetitions"]
    assert type(repetitions) is int
    assert 1 <= repetitions <= 3
    assert manifest["tasks"]
    expected_keys = [
        hashlib.sha256(json.dumps(task, sort_keys=True, allow_nan=False).encode()).hexdigest()
        for task in manifest["tasks"]
    ] * 4
    expected_conditions = {
        "stream",
        "saved-stored",
        "saved-deflate",
        "cache-stored-fit",
        "cache-stored-pressure",
        "cache-deflate-fit",
        "cache-deflate-pressure",
    }
    expected_cases = {
        (condition, repeat) for condition in expected_conditions for repeat in range(repetitions)
    }
    comparisons = [a for a in report["attempts"] if a["phase"] == "comparison"]
    assert len(comparisons) == len(expected_cases)
    assert {(a["condition"], a["repeat"]) for a in comparisons} == expected_cases
    assert all(a["status"] == "COMPLETED" for a in comparisons)
    plan = json.loads((root / "plan.json").read_text())
    assert (
        plan["manifest"]
        == hashlib.sha256(
            json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    )
    conditions = dict(plan["conditions"])
    assert set(conditions) == expected_conditions
    expected_exposures = 4 * len(manifest["tasks"])
    reference = None
    targets = archives = cases = 0
    cost = {(row["condition"], row["repeat"]): row for row in report["matched_total_cost"]}
    assert len(report["matched_total_cost"]) == len(expected_cases)
    assert set(cost) == expected_cases
    for attempt in report["attempts"]:
        if attempt["phase"] != "comparison":
            continue
        path = root / attempt["path"]
        events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
        delivered = [e for e in events if e["event"] == "delivered"]
        consumed = [e for e in events if e["event"] == "consumed"]
        updates = [e for e in events if e["event"] == "update"]
        case = json.loads((path / "case.json").read_text())
        settings = {
            "mode": "stream",
            "compression": "stored",
            "cache_bytes": min(2**30, environment["storage_bytes"]),
            **conditions[attempt["condition"]],
            **plan["tuning"],
        }
        label = attempt["condition"].split("-")
        assert settings["mode"] == label[0]
        if len(label) > 1:
            assert settings["compression"] == label[1]
        assert all(case[key] == value for key, value in settings.items())
        assert case["storage_bytes"] == environment["storage_bytes"]
        batch = case.get("batch_datasets", 1)
        assert batch == environment.get("batch_datasets", 1)
        assert type(batch) is int
        assert batch > 0
        assert case["manifest"] == manifest
        declared = {
            k: v
            for k, v in environment["training"].items()
            if k not in ("max_wall_seconds", "max_steps")
        }
        effective = {
            k: v for k, v in case["config"].items() if k not in ("max_wall_seconds", "max_steps")
        }
        assert effective == declared
        assert case["config"]["max_steps"] == expected_exposures // batch
        assert case["passes"] == 4
        assert len(delivered) == len(consumed) == expected_exposures
        assert len(updates) * batch == expected_exposures
        assert [e["key"] for e in delivered] == expected_keys
        trace = [(e["key"], e["content"]) for e in delivered]
        reference = trace if reference is None else reference
        assert trace == reference, "delivery conditions changed task contents/order"
        total = 0
        for i, (given, used) in enumerate(zip(delivered, consumed, strict=True)):
            assert given["exposure"] == used["exposure"] == i
            assert given["key"] == used["key"]
            assert given["task_id"] == used["task_id"]
            assert given["targets"] == used["targets"]
            assert given["context"] + given["targets"] == given["rows"]
            total += used["targets"]
            if (i + 1) % batch == 0:
                update = updates[i // batch]
                assert update["targets"] == total
                assert update["step"] == i // batch + 1
                assert update["task_ids"] == [
                    e["episode_id"] for e in delivered[i + 1 - batch : i + 1]
                ]
        batch_events = [e for e in events if e["event"] == "batch_consumed"]
        expected_wait = sum(
            e["wait_seconds"] for e in (batch_events if "batch_datasets" in case else delivered)
        )
        assert math.isclose(attempt["report"]["data_wait_seconds"], expected_wait)
        assert total == attempt["report"]["consumed_targets"]
        assert math.isclose(
            attempt["report"]["targets_per_allocation_minute"], 60 * total / attempt["seconds"]
        )
        row = cost[attempt["condition"], attempt["repeat"]]
        cutoff = attempt["started_monotonic"] + row["allocation_seconds"]
        completed = [e for e in updates if e["monotonic"] <= cutoff]
        assert row["targets"] == (completed[-1]["targets"] if completed else 0)
        retained = {}
        for event in events:
            if event["event"] == "written":
                assert event["key"] not in retained
                retained[event["key"]] = event
            elif event["event"] == "evicted":
                assert event["key"] in retained
                del retained[event["key"]]
        archive_paths = list((path / "tasks").glob("*.zip"))
        assert {archive.stem for archive in archive_paths} == set(retained)
        if case["mode"] == "saved":
            assert set(retained) == set(expected_keys)
        content_by_key = dict(trace)
        for archive in archive_paths:
            receipt = json.loads(archive.with_suffix(".json").read_text())
            written = retained[archive.stem]
            assert archive.stat().st_size == receipt["size_bytes"]
            assert (
                archive.stat().st_size + archive.with_suffix(".json").stat().st_size
                == written["bytes"]
            )
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt["sha256"]
            assert receipt["sha256"] == written["sha256"]
            assert written["content"] == content_by_key[archive.stem]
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
    assert recovery["physical_restart_updates"] == recovery["logical_restart_updates"] + int(
        bool(recovery["rollback_repeated_task_ids"])
    )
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

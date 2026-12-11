"""Economic reporting uses audited raw prefixes and retains unsuccessful overhead."""

import hashlib
import itertools
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/report_delivery_cost.py"


def _write(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))


def _packet(root: Path) -> None:
    manifest = {"tasks": [{"fixture_task": 1}]}
    training = {"device": "cpu", "max_steps": 4}
    key = hashlib.sha256(json.dumps(manifest["tasks"][0], sort_keys=True).encode()).hexdigest()
    _write(root / "manifest.json", manifest)
    _write(
        root / "environment.json",
        {
            "revision": "fixture",
            "device": "cpu",
            "repetitions": 3,
            "training": training,
            "storage_bytes": 5 * 2**30,
        },
    )
    (root / "source.patch").write_text("")
    attempts: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    conditions = [
        "stream",
        "saved-stored",
        "saved-deflate",
        "cache-stored-fit",
        "cache-stored-pressure",
        "cache-deflate-fit",
        "cache-deflate-pressure",
    ]
    settings = {
        name: {
            "mode": name.split("-")[0],
            "compression": "deflate" if "deflate" in name else "stored",
            "cache_bytes": 2**30,
        }
        for name in conditions
    }
    _write(
        root / "plan.json",
        {
            "manifest": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
            "conditions": list(settings.items()),
            "tuning": {"workers": 1, "prefetch": 1},
        },
    )
    for repeat, condition in itertools.product(range(3), conditions):
        times = [3, 5, 7, 9] if condition == "stream" else [5, 6, 7, 8]
        name = f"{condition}-{repeat}"
        events = [{"event": "case_started", "monotonic": 101}]
        for i, seconds in enumerate(times):
            given = {
                "key": key,
                "content": "hash",
                "exposure": i,
                "task_id": "task",
                "targets": 2,
                "context": 2,
                "rows": 4,
                "episode_id": "episode",
                "wait_seconds": 0,
            }
            events += [
                {"event": "delivered", **given},
                {"event": "consumed", **given},
                {
                    "event": "update",
                    "targets": 2 * (i + 1),
                    "step": i + 1,
                    "task_ids": ["episode"],
                    "monotonic": 100 + seconds,
                },
                {
                    "event": "pass_complete",
                    "pass_number": i + 1,
                    "seconds": seconds - 1,
                    "targets": 2 * (i + 1),
                    "exposures": i + 1,
                },
            ]
        path = root / name
        path.mkdir()
        _write(
            path / "case.json",
            {
                "batch_datasets": 1,
                "manifest": manifest,
                "config": training,
                "passes": 4,
                **settings[condition],
                "workers": 1,
                "prefetch": 1,
                "storage_bytes": 5 * 2**30,
            },
        )
        if condition.startswith("saved"):
            archive = path / "tasks" / f"{key}.zip"
            archive.parent.mkdir()
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("fixture.txt", "arithmetic fixture")
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            _write(
                archive.with_suffix(".json"), {"sha256": sha, "size_bytes": archive.stat().st_size}
            )
            events.insert(
                1,
                {
                    "event": "written",
                    "key": key,
                    "sha256": sha,
                    "content": "hash",
                    "bytes": archive.stat().st_size + archive.with_suffix(".json").stat().st_size,
                },
            )
        (path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        points = {
            str(i + 1): {"seconds": seconds, "targets": 2 * (i + 1), "exposures": i + 1}
            for i, seconds in enumerate(times)
        }
        attempts.append(
            {
                "path": name,
                "condition": condition,
                "repeat": repeat,
                "phase": "comparison",
                "status": "COMPLETED",
                "seconds": times[-1],
                "started_monotonic": 100,
                "peak_storage_bytes": 2**30,
                "report": {
                    "status": "COMPLETED",
                    "consumed_targets": 8,
                    "targets_per_allocation_minute": 480 / times[-1],
                    "peak_storage_bytes": 0,
                    "matched_workload": points,
                    "peak_case_storage_bytes": 2**30,
                    "data_wait_seconds": 0,
                },
            }
        )
        costs.append(
            {
                "condition": condition,
                "repeat": repeat,
                "allocation_seconds": 8,
                "targets": 6 if condition == "stream" else 8,
            }
        )
    attempts += [
        {"phase": "pilot", "status": "INCOMPLETE", "seconds": 1, "peak_storage_bytes": 2**30},
        {
            "phase": "recovery",
            "status": "COMPLETED",
            "seconds": 2,
            "path": "recovery",
            "peak_storage_bytes": 2**30,
        },
    ]
    _write(
        root / "recovery/recovery.json",
        {
            "status": "PASS",
            "physical_optimizer_updates": 3,
            "physical_restart_updates": 2,
            "logical_restart_updates": 1,
            "rollback_repeated_task_ids": ["task"],
        },
    )
    _write(root / "recovery/budget.json", {"updates": 3})
    _write(
        root / "report.json",
        {
            "status": "COMPLETED",
            "seconds": 179,
            "attempts": attempts,
            "matched_total_cost": costs,
            "hosted_execution": "NOT_RUN",
        },
    )


def _run(tmp_path: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    pricing = tmp_path / "pricing.json"
    _write(
        pricing,
        {
            "currency": "TEST",
            "allocation_cost_per_hour": 3600,
            "storage_cost_per_gib_hour": 3600,
            "rate_source": "arithmetic fixture",
        },
    )
    out = tmp_path / "cost.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path / "packet"),
            "--pricing",
            str(pricing),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result, out


def test_cost_report_charges_startup_and_unsuccessful_overhead(tmp_path: Path) -> None:
    _packet(tmp_path / "packet")
    result, out = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert report["status"] == "PRICED_MEASUREMENTS_NOT_BILLING"
    first = report["matched_workload"]["1"]["stream"]
    assert first["cost_per_target"]["median"] == 3
    assert report["experiment"]["total_cost"] == 358
    assert report["experiment"]["noncomparison_attempt_cost"] == 6
    assert report["experiment"]["unattributed_wall_cost"] == 10
    assert report["matched_budget"]["budget"] == 16
    assert [row["targets"] for row in report["matched_budget"]["cases"]] == [
        6,
        8,
        8,
        8,
        8,
        8,
        8,
    ] * 3
    assert report["observed_reuse"]["saved-stored"]["cheaper_than_stream_at_passes"] == [4]
    assert report["observed_reuse"]["saved-stored"]["recommendation"] == "OBSERVED_SEPARATION"
    assert len(report["packet_sha256"]) == 64


def test_cost_report_rejects_forged_prefix_even_when_raw_and_summary_agree(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    report = json.loads((root / "report.json").read_text())
    for case in report["attempts"]:
        if case["phase"] != "comparison":
            continue
        case["report"]["matched_workload"]["1"]["targets"] = 200
        path = root / case["path"] / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for event in events:
            if event["event"] == "pass_complete" and event["pass_number"] == 1:
                event["targets"] = 200
        path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    _write(root / "report.json", report)
    result, out = _run(tmp_path)
    assert result.returncode != 0
    assert not out.exists()


def test_cost_report_rejects_incomplete_packet(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    report = json.loads((root / "report.json").read_text())
    report["status"] = "INCOMPLETE"
    _write(root / "report.json", report)
    result, out = _run(tmp_path)
    assert result.returncode != 0
    assert not out.exists()


def test_legacy_storage_scope_is_explicit(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    document = json.loads((root / "report.json").read_text())
    for case in document["attempts"]:
        if case["phase"] == "comparison":
            del case["report"]["peak_case_storage_bytes"]
            case["report"]["peak_storage_bytes"] = 2**30
    _write(root / "report.json", document)
    result, out = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert {row["storage_scope"] for row in report["matched_budget"]["cases"]} == {
        "task_store_only"
    }
    assert report["matched_workload"]["1"]["stream"]["cost_per_target"]["median"] == 3


def test_cost_report_rejects_missing_saved_archives(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    for path in (root / "saved-stored-0/tasks").iterdir():
        path.unlink()
    result, out = _run(tmp_path)
    assert result.returncode != 0
    assert not out.exists()


def test_cost_report_rejects_mislabeled_delivery_condition(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    path = root / "saved-stored-0/case.json"
    document = json.loads(path.read_text())
    document["mode"] = "stream"
    _write(path, document)
    result, out = _run(tmp_path)
    assert result.returncode != 0
    assert not out.exists()


def test_cost_report_rejects_swapped_condition_labels(tmp_path: Path) -> None:
    root = tmp_path / "packet"
    _packet(root)
    path = root / "report.json"
    document = json.loads(path.read_text())
    swapped = {"stream": "saved-stored", "saved-stored": "stream"}
    for row in document["attempts"] + document["matched_total_cost"]:
        if row.get("repeat") == 0 and row.get("condition") in swapped:
            row["condition"] = swapped[row["condition"]]
    _write(path, document)
    result, out = _run(tmp_path)
    assert result.returncode != 0
    assert not out.exists()

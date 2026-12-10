import json
from pathlib import Path
from typing import Any

from r0.modules.delivery import build_manifest, run_supply_case
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def test_sustained_stream_uses_fresh_tasks_and_excludes_warmup(tmp_path: Path) -> None:
    report = run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        workers=2,
        prefetch=4,
        warmup_seconds=0.01,
        measure_seconds=0.01,
        min_updates=16,
    )
    assert report["status"] == "COMPLETED"
    assert report["measured_updates"] >= 16
    assert report["warmup_updates"] >= 8
    assert report["measured_targets"] == report["measured_updates"] * 8
    assert report["fresh_tasks"] is True
    assert report["peak_inflight"] <= 4
    assert report["accounting_reconciled"] is True
    events = [
        json.loads(line) for line in (tmp_path / "supply-events.jsonl").read_text().splitlines()
    ]
    used = [e for e in events if e["event"] == "delivered"]
    assert len({e["key"] for e in used}) == len(used)
    assert report["measured_updates"] < len(used)


def test_resident_reference_has_no_generation_during_measurement(tmp_path: Path) -> None:
    report = run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        mode="resident",
        warmup_seconds=0.01,
        measure_seconds=0.01,
        min_updates=16,
    )
    assert report["status"] == "COMPLETED"
    assert report["distinct_consumed_tasks"] == 8
    assert report["fresh_tasks"] is False
    assert report["generation_training_overlap_seconds"] == 0


def test_supply_conclusion_requires_sustained_overlap_and_conservative_throughput() -> None:
    from r0.modules.delivery import compare_supply_attempts

    def attempt(mode: str, repeat: int, rate: float, wait: float = 0.01) -> dict[str, Any]:
        return {
            "condition": mode,
            "repeat": repeat,
            "status": "COMPLETED",
            "report": {
                "status": "COMPLETED",
                "targets_per_second": rate,
                "data_wait_fraction": wait,
                "production_to_consumption_ratio": 1.0,
                "measured_seconds": 60,
                "warmup_seconds": 10,
                "measured_updates": 256,
                "measured_datasets": 256,
                "accounting_reconciled": True,
                "generation_training_overlap_seconds": 0 if mode == "resident" else 2,
                "fresh_tasks": mode != "resident",
                "prefetch": 4,
            },
        }

    records = [attempt("resident", i, 100) for i in range(3)]
    records += [attempt("w2-q4", i, 98) for i in range(3)]
    records += [attempt("w1-q4", i, 70, 0.3) for i in range(3)]
    result = compare_supply_attempts(records, device="cuda")
    assert result["w2-q4"]["verdict"] == "KEEPS_UP"
    assert result["w1-q4"]["verdict"] == "SUPPLY_LIMITED"
    records[3]["report"]["instrumented"] = True
    assert (
        compare_supply_attempts(records, device="cuda")["w2-q4"]["verdict"]
        == "INSUFFICIENT_EVIDENCE"
    )
    records[3]["report"]["instrumented"] = False
    for row in records:
        row["report"]["measured_updates"] = 8
        row["report"]["measured_datasets"] = 2048
    assert compare_supply_attempts(records, device="cuda")["w2-q4"]["verdict"] == "KEEPS_UP"
    records[-1]["report"]["measured_seconds"] = 1
    assert (
        compare_supply_attempts(records, device="cuda")["w1-q4"]["verdict"]
        == "INSUFFICIENT_EVIDENCE"
    )
    assert compare_supply_attempts(records, device="cpu")["w2-q4"]["verdict"] == "CPU_ONLY"
    records[3]["report"]["production_to_consumption_ratio"] = 0.5
    assert compare_supply_attempts(records, device="cuda")["w2-q4"]["verdict"] != "KEEPS_UP"
    records[3]["report"]["production_to_consumption_ratio"] = 1.0
    records[3]["report"]["generation_training_overlap_seconds"] = 0
    assert compare_supply_attempts(records, device="cuda")["w2-q4"]["verdict"] != "KEEPS_UP"


def test_supply_report_refuses_unmatched_generation_identity(tmp_path: Path) -> None:
    from r0.modules.delivery import summarize_supply_case

    run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        warmup_seconds=0.01,
        measure_seconds=0.01,
        min_updates=8,
    )
    path = tmp_path / "supply-events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    next(e for e in events if e["event"] == "generated")["key"] = "wrong-request"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    assert summarize_supply_case(tmp_path)["status"] == "INCOMPLETE"


def test_dataset_batches_count_datasets_separately_from_optimizer_updates(tmp_path: Path) -> None:
    report = run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        batch_size=4,
        prefetch=4,
        warmup_seconds=0.01,
        measure_seconds=0.01,
        min_updates=8,
    )
    assert report["status"] == "COMPLETED"
    assert report["measured_datasets"] == report["measured_updates"] * 4
    assert report["measured_targets"] == report["measured_datasets"] * 8
    assert report["peak_inflight"] <= 16
    assert report["accounting_reconciled"] is True


def test_failed_reference_still_produces_an_inconclusive_report() -> None:
    from r0.modules.delivery import compare_supply_attempts

    rows = [
        {
            "condition": "resident",
            "repeat": 0,
            "status": "INCOMPLETE",
            "report": {
                "status": "INCOMPLETE",
                "targets_per_second": None,
                "data_wait_fraction": None,
            },
        },
        {
            "condition": "w1-q4",
            "repeat": 0,
            "status": "COMPLETED",
            "report": {"status": "COMPLETED", "targets_per_second": 10, "data_wait_fraction": 0.1},
        },
    ]
    assert (
        compare_supply_attempts(rows, device="cuda")["w1-q4"]["verdict"] == "INSUFFICIENT_EVIDENCE"
    )


def test_resource_failures_include_cpu_allocator_and_full_disk() -> None:
    from r0.modules.delivery import resource_failure_reason

    assert (
        resource_failure_reason("RuntimeError", "DefaultCPUAllocator: can't allocate memory")
        == "host-memory limit"
    )
    assert (
        resource_failure_reason("OSError", "[Errno 28] No space left on device") == "storage limit"
    )
    assert resource_failure_reason("RuntimeError", "CUDA out of memory") == "gpu-memory limit"
    assert resource_failure_reason("ValueError", "wrong task identity") is None

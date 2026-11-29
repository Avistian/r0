"""Bind cost-estimate custody to guarded coverage output and resume."""

import fcntl
import json
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.cost_allocation import (
    CostAwareAllocation,
    cost_allocation_from_json,
)
from r0.modules.generation.lib.coverage import coverage_shard, run_coverage_shard
from r0.modules.generation.lib.coverage_report import inspect_coverage
from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.job import JobResult
from r0.modules.generation.lib.manifest_identity import same_manifest_document


def load_cost_allocation(path: Path) -> CostAwareAllocation:
    with path.open("rb") as source:
        data = source.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2:
        raise ValueError("cost allocation exceeds 32 MiB")
    return cost_allocation_from_json(data.decode("utf-8"))


def _check(record: CostAwareAllocation, out: Path) -> None:
    path = out / "cost-allocation.json"
    if not path.exists():
        if (out / "coverage-plan.json").exists() or (out / "shards").exists():
            raise ValueError("refusing unbound cost allocation output")
        return
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("output belongs to a different cost allocation receipt")
    if not same_manifest_document(path.read_text(), record.to_json()):
        raise ValueError("output belongs to a different cost allocation receipt")


def run_cost_aware_shard(
    record: CostAwareAllocation,
    index: int,
    out: Path,
    *,
    workers: int = 1,
    retry_failed: bool = False,
) -> JobResult:
    record = cost_allocation_from_json(record.to_json())
    coverage_shard(record.plan, index)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".cost-allocation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _check(record, out)
        path = out / "cost-allocation.json"
        if not path.exists():
            write_record(path, json.loads(record.to_json()))
    return run_coverage_shard(record.plan, index, out, workers=workers, retry_failed=retry_failed)


def inspect_cost_allocation(record: CostAwareAllocation, out: Path) -> dict[str, Any]:
    record = cost_allocation_from_json(record.to_json())
    _check(record, out)
    return {
        "cost_allocation_id": record.identity,
        "residual_probabilities": dict(record.residual_probabilities),
        "estimated_microseconds": record.estimated_microseconds,
        "estimate_limit_microseconds": record.estimate_limit_microseconds,
        "actual_compute": "NOT_MEASURED",
        "coverage": inspect_coverage(record.plan, out),
        "policy": "cost-normalized compute shares with reserved task minimums",
        "training_consumption": "NOT_MEASURED",
        "adaptive_feedback": "NOT_USED",
    }

"""Bind cost-estimate custody to guarded coverage output and resume."""

import fcntl
import json
from pathlib import Path
from typing import Any, cast

from r0.modules.generation.lib.cost_allocation import (
    CostAwareAllocation,
    GenerationCostEstimate,
    allocate_cost_aware,
    cost_allocation_from_json,
)
from r0.modules.generation.lib.coverage import (
    coverage_plan_from_json,
    coverage_shard,
    run_coverage_shard,
)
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


def write_cost_allocation(config: Path, out: Path) -> CostAwareAllocation:
    """Create a replayable allocation from a bounded explicit estimate request.

    Repeating an identical request is safe. Refuse to overwrite another receipt,
    including a change of evidence reference that happens to keep the same quotas.
    """
    with config.open("rb") as source:
        data = source.read(16 * 1024**2 + 1)
    if len(data) > 16 * 1024**2:
        raise ValueError("cost allocation request exceeds 16 MiB")
    value = json.loads(data)
    if type(value) is not dict:
        raise ValueError("cost allocation request must be an object")
    raw = cast(dict[str, Any], value)
    if set(raw) != {"version", "template", "estimates", "estimate_limit_microseconds"}:
        raise ValueError("cost allocation request fields differ")
    if raw["version"] != "cost-aware-request-v1":
        raise ValueError("unknown cost allocation request version")
    estimates = raw["estimates"]
    if type(estimates) is not list or not 1 <= len(cast(list[Any], estimates)) <= 4096:
        raise ValueError("cost estimates must be a bounded array")
    try:
        record = allocate_cost_aware(
            coverage_plan_from_json(json.dumps(raw["template"])),
            tuple(GenerationCostEstimate(**item) for item in cast(list[Any], estimates)),
            estimate_limit_microseconds=raw["estimate_limit_microseconds"],
        )
    except TypeError as error:
        raise ValueError("invalid cost estimate fields") from error
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(out.name + ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            if load_cost_allocation(out).to_json() != record.to_json():
                raise ValueError("refusing to overwrite a different cost allocation")
        else:
            write_record(out, json.loads(record.to_json()))
    return record

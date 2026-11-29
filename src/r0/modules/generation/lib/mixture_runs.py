"""Bind sampled mixture custody to guarded coverage output and resume."""

import fcntl
import json
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.coverage import coverage_shard, run_coverage_shard
from r0.modules.generation.lib.coverage_report import inspect_coverage
from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.job import JobResult
from r0.modules.generation.lib.mixture_sampling import (
    SampledCoverageMixture,
    sampled_mixture_from_json,
)


def load_sampled_mixture(path: Path) -> SampledCoverageMixture:
    with path.open("rb") as source:
        data = source.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2:
        raise ValueError("sampled mixture exceeds 32 MiB")
    return sampled_mixture_from_json(data.decode("utf-8"))


def _check(record: SampledCoverageMixture, out: Path) -> None:
    path = out / "mixture-sampling.json"
    if not path.exists():
        if (out / "coverage-plan.json").exists() or (out / "shards").exists():
            raise ValueError("refusing unbound sampled mixture output")
        return
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("output belongs to a different mixture sampling receipt")
    stored = json.dumps(
        json.loads(path.read_text()), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if stored != record.to_json():
        raise ValueError("output belongs to a different mixture sampling receipt")


def run_mixture_shard(
    record: SampledCoverageMixture,
    index: int,
    out: Path,
    *,
    workers: int = 1,
    retry_failed: bool = False,
) -> JobResult:
    record = sampled_mixture_from_json(record.to_json())
    coverage_shard(record.plan, index)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".mixture.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _check(record, out)
        path = out / "mixture-sampling.json"
        if not path.exists():
            write_record(path, json.loads(record.to_json()))
    return run_coverage_shard(record.plan, index, out, workers=workers, retry_failed=retry_failed)


def inspect_mixture(record: SampledCoverageMixture, out: Path) -> dict[str, Any]:
    record = sampled_mixture_from_json(record.to_json())
    _check(record, out)
    return {
        "mixture_id": record.identity,
        "residual_probabilities": dict(
            zip((key for key, _ in record.counts), record.probabilities, strict=True)
        ),
        "requested_counts": dict(record.counts),
        "coverage": inspect_coverage(record.plan, out),
        "policy": "sampled Gamma-normalized weights then exact quotas with reserved minimums",
        "training_consumption": "NOT_MEASURED",
        "adaptive_feedback": "NOT_USED",
    }

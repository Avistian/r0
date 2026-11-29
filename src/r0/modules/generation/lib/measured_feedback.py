"""Fresh bounded pilot measurements with retained local source custody.

Hashes bind records; they do not authenticate a fabricated local clock receipt.
Verification trusts the instrumented local runner and retained measurement file.
"""

import hashlib
import json
import os
import platform
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from r0.modules.generation.lib.coverage import (
    CoveragePlan,
    coverage_allocations,
    coverage_shard,
    run_coverage_shard,
)
from r0.modules.generation.lib.coverage_replacements import seal_coverage
from r0.modules.generation.lib.loading import load_group
from r0.modules.generation.lib.requests import record_matches
from r0.modules.generation.lib.source_acceptance import bound_source_acceptance
from r0.modules.generation.lib.synthetic_probes import (
    DEFAULT_PROBE_PROTOCOL,
    SyntheticProbeProtocol,
    probe_context,
)

COST_BASIS = "single-worker-cpu-guarded-coordinator-wall-ns-per-attempted-candidate"


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _admit(plan: CoveragePlan) -> None:
    if (
        type(plan) is not CoveragePlan
        or not plan.require_fresh
        or plan.total > 256
        or len(plan.strata) > 16
    ):
        raise ValueError("measured pilots require a fresh plan of <=256 candidates and <=16 strata")
    if any(s.request.device != "cpu" for s in plan.strata):
        raise ValueError("measured pilots require CPU")
    if any(a.shards > 1 for a in coverage_allocations(plan)):
        raise ValueError("measured pilots require one guarded shard per nonempty stratum")


def _implementation_identity() -> str:
    root = Path(__file__).parents[3]
    return digest(
        [
            (path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
            for path in sorted(root.rglob("*.py"))
        ]
    )


def _save_receipt(path: Path, value: dict[str, Any]) -> None:
    # This path was exclusively reserved by this pilot. Atomic snapshots preserve
    # all completed measurements if a later invocation is interrupted.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name + ".", delete=False
    ) as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def run_measured_coverage_pilot(
    plan: CoveragePlan, out: Path, receipt_path: Path
) -> dict[str, Any]:
    """Run a bounded fresh pilot, preserving unavailable/failed measurements.

    No resume or implicit retries. Wall time includes startup, locking, generation,
    validation and archive IO. Seal/probe inspection is outside the timed interval.
    Resource-failed/incomplete runs have no usable per-candidate cost.
    """
    _admit(plan)
    if out.exists() or out.is_symlink() or receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("pilot output and receipt must be fresh")
    if receipt_path.resolve().is_relative_to(out.resolve()):
        raise ValueError("measurement receipt must be outside sealed output")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    receipt: dict[str, Any] = {
        "version": "guarded-pilot-measurement-v1",
        "plan_id": plan.identity,
        "plan": json.loads(plan.to_json()),
        "workers": 1,
        "device": "cpu",
        "cost_basis": COST_BASIS,
        "tree_sha256": None,
        "instrumentation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "implementation_sha256": _implementation_identity(),
        "host": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "measurements": [],
        "status": "running",
        "trust": (
            "local instrumented clock receipt; hashes establish binding, "
            "not independent timing authenticity"
        ),
    }
    # Exclusive creation prevents overwriting another local measurement packet.
    with receipt_path.open("x") as handle:
        handle.write(canonical(receipt))
    measurements: list[dict[str, Any]] = receipt["measurements"]
    for allocation in coverage_allocations(plan):
        if not allocation.count:
            continue
        shard = coverage_shard(plan, allocation.first_shard)
        start = time.monotonic_ns()
        try:
            result = run_coverage_shard(plan, shard.index, out, workers=1)
        except BaseException as error:
            measurements.append(
                {
                    "stratum": allocation.key,
                    "shard": shard.index,
                    "request_id": digest(asdict(shard.request)),
                    "elapsed_ns": time.monotonic_ns() - start,
                    "status": "interrupted",
                    "error_type": type(error).__name__,
                }
            )
            receipt["status"] = "interrupted"
            _save_receipt(receipt_path, receipt)
            raise
        measurements.append(
            {
                "stratum": allocation.key,
                "shard": shard.index,
                "request_id": digest(asdict(shard.request)),
                "elapsed_ns": time.monotonic_ns() - start,
                "status": "returned",
                "result": asdict(result),
            }
        )
        _save_receipt(receipt_path, receipt)
        if result.timed_out or result.summary is None:
            receipt["status"] = "unavailable"
            _save_receipt(receipt_path, receipt)
            return receipt
    receipt["implementation_after_sha256"] = _implementation_identity()
    if receipt["implementation_after_sha256"] != receipt["implementation_sha256"]:
        receipt["status"] = "source_changed_during_pilot"
        _save_receipt(receipt_path, receipt)
        return receipt
    try:
        seal = seal_coverage(plan, out)
    except ValueError:
        receipt["status"] = "unavailable"
    else:
        receipt["tree_sha256"] = seal["tree_sha256"]
        receipt["status"] = "terminal"
    _save_receipt(receipt_path, receipt)
    return receipt


def _read_receipt(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("measurement receipt requires a bounded regular file")
    value = json.loads(path.read_text())
    if type(value) is not dict:
        raise ValueError("measurement receipt must be an object")
    return cast(dict[str, Any], value)


def collect_synthetic_feedback(
    plan: CoveragePlan,
    out: Path,
    receipt_path: Path,
    protocol: SyntheticProbeProtocol = DEFAULT_PROBE_PROTOCOL,
) -> dict[str, Any]:
    """Verify retained source custody and derive context-only diagnostics.

    Query labels never enter diagnostics. The source tree hash binds the entire
    artifact; changing any artifact requires a new seal, not a policy-score change.
    """
    _admit(plan)
    if not (out / "coverage-seal.json").is_file():
        raise ValueError("feedback requires already sealed terminal source output")
    receipt = _read_receipt(receipt_path)
    seal = seal_coverage(plan, out)
    for field in ("implementation_sha256", "implementation_after_sha256", "instrumentation_sha256"):
        token = receipt.get(field)
        if (
            type(token) is not str
            or len(token) != 64
            or any(c not in "0123456789abcdef" for c in token)
        ):
            raise ValueError("measurement receipt lacks implementation identity")
    if (
        receipt.get("version") != "guarded-pilot-measurement-v1"
        or receipt.get("plan_id") != plan.identity
        or receipt.get("plan") != json.loads(plan.to_json())
        or receipt.get("tree_sha256") != seal["tree_sha256"]
        or receipt.get("status") != "terminal"
        or type(receipt.get("workers")) is not int
        or receipt.get("workers") != 1
        or receipt.get("device") != "cpu"
        or receipt.get("cost_basis") != COST_BASIS
        or receipt.get("implementation_after_sha256") != receipt.get("implementation_sha256")
    ):
        raise ValueError("measurement receipt does not bind this terminal CPU pilot")
    measurements = receipt.get("measurements")
    allocations = [a for a in coverage_allocations(plan) if a.count]
    if type(measurements) is not list or len(cast(list[Any], measurements)) != len(allocations):
        raise ValueError("pilot measurements must cover each nonempty stratum once")
    strata: list[dict[str, Any]] = []
    for allocation, measurement in zip(allocations, cast(list[Any], measurements), strict=True):
        shard = coverage_shard(plan, allocation.first_shard)
        expected = (allocation.key, shard.index, digest(asdict(shard.request)))
        if type(measurement) is not dict:
            raise ValueError("pilot measurement must be an object")
        measurement = cast(dict[str, Any], measurement)
        if (
            type(measurement.get("shard")) is not int
            or tuple(measurement.get(k) for k in ("stratum", "shard", "request_id")) != expected
        ):
            raise ValueError("pilot measurement stratum/request mismatch")
        elapsed = measurement.get("elapsed_ns")
        result = measurement.get("result")
        if (
            type(elapsed) is not int
            or not 0 < elapsed <= 10**18
            or measurement.get("status") != "returned"
            or type(result) is not dict
        ):
            raise ValueError("unavailable pilot measurement")
        result = cast(dict[str, Any], result)
        summary = result.get("summary")
        if (
            type(summary) is not dict
            or json.loads(result["stdout"]) != summary
            or result.get("timed_out") is not False
        ):
            raise ValueError("pilot measurement lacks a matching terminal raw worker report")
        summary = cast(dict[str, Any], summary)
        report = seal["report"]["strata"][allocation.key]
        if (
            any(
                type(summary.get(k)) is not int
                for k in ("attempted", "completed", "failed", "pending", "generated")
            )
            or type(result.get("returncode")) is not int
            or summary.get("attempted") != allocation.count
            or summary.get("pending") != 0
            or report["committed"] + report["failed_unresolved"] != allocation.count
            or summary.get("completed") != report["committed"]
            or summary.get("failed") != report["failed_unresolved"]
            or summary.get("generated") != report["committed"]
            or summary.get("device") != "cpu"
            or result.get("returncode") != (0 if report["failed_unresolved"] == 0 else 1)
        ):
            raise ValueError("pilot newly-attempted denominator differs from terminal artifacts")
        tasks: list[dict[str, Any]] = []
        for archive_path in sorted((out / "shards" / f"{shard.index:08d}").rglob("data-*.zip")):
            if not archive_path.with_suffix(".json").exists():
                continue
            with archive_path.open("rb") as handle:
                archive_hash = hashlib.file_digest(handle, "sha256").hexdigest()
            with zipfile.ZipFile(archive_path) as archive:
                records = {
                    int(name.split("/")[0]): json.loads(archive.read(name))["recipe"]
                    for name in archive.namelist()
                    if name.endswith("/card.json")
                }
            for task in load_group(archive_path):
                task_id = json.loads(task.recipe_json)["task_id"]
                record = records[task_id]
                if not record_matches(record, shard.request, task_id):
                    raise ValueError("probe source does not match pilot request")
                acceptance = bound_source_acceptance(record)
                eligible = not acceptance["exhausted_by_source"]
                tasks.append(
                    {
                        "task_id": task_id,
                        "source_task_id": task.source_task_id,
                        "archive_sha256": archive_hash,
                        "record_sha256": digest(record),
                        "acceptance": acceptance,
                        "probe": probe_context(task, protocol)
                        if eligible
                        else {"status": "unavailable", "reason": "source_exhausted"},
                    }
                )
        tasks.sort(key=lambda item: item["task_id"])
        available = [t["probe"] for t in tasks if t["probe"]["status"] == "available"]
        strata.append(
            {
                "key": allocation.key,
                "attempted": allocation.count,
                "committed": report["committed"],
                "failed": report["failed_unresolved"],
                "accepted_by_source": report["accepted_by_source"],
                "exhausted_by_source": report["exhausted_by_source"],
                "source_acceptance_unassessed": report["source_acceptance_unassessed"],
                "cost_ns": elapsed,
                "cost_denominator": allocation.count,
                "probe_available": len(available),
                "tasks": tasks,
                "difficulty_ppm": sum(p["difficulty_ppm"] for p in available) // len(available)
                if available
                else None,
                "complementarity_ppm": sum(p["complementarity_ppm"] for p in available)
                // len(available)
                if available
                else None,
            }
        )
    return {
        "version": "synthetic-feedback-v1",
        "plan_id": plan.identity,
        "tree_sha256": seal["tree_sha256"],
        "measurement_sha256": digest(receipt),
        "cost_basis": COST_BASIS,
        "protocol": asdict(protocol),
        "strata": strata,
        "training_consumption": "NOT_MEASURED",
        "downstream_benefit": "NOT_MEASURED",
    }


def verify_synthetic_feedback(
    feedback: dict[str, Any], plan: CoveragePlan, out: Path, receipt_path: Path
) -> None:
    try:
        protocol = SyntheticProbeProtocol(**feedback["protocol"])
    except (KeyError, TypeError) as error:
        raise ValueError("invalid feedback protocol") from error
    if canonical(feedback) != canonical(
        collect_synthetic_feedback(plan, out, receipt_path, protocol)
    ):
        raise ValueError("feedback differs from retained pilot source/measurement/probes")

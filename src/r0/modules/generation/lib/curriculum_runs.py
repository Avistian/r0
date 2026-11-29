"""Persistent curriculum manifests compose the existing guarded shard coordinator."""

import fcntl
import json
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.coverage import run_coverage_shard
from r0.modules.generation.lib.coverage_report import inspect_coverage
from r0.modules.generation.lib.curriculum import (
    CurriculumPlan,
    curriculum_phase_plan,
    curriculum_shard,
)
from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.job import JobResult
from r0.modules.generation.lib.manifest_identity import same_manifest_document


def _check_manifest(plan: CurriculumPlan, out: Path) -> None:
    path = out / "curriculum-plan.json"
    if not path.exists():
        if (out / "phases").exists():
            raise ValueError("refusing unbound curriculum phase outputs")
        return
    if path.stat().st_size > 16 * 1024**2 or not same_manifest_document(
        path.read_text(), plan.to_json()
    ):
        raise ValueError("output belongs to a different curriculum")


def run_curriculum_shard(
    plan: CurriculumPlan,
    index: int,
    out: Path,
    *,
    workers: int = 1,
    retry_failed: bool = False,
) -> JobResult:
    """Materialize one bounded shard; logical phase order is not consumption proof.

    Independent shards may be prepared out of order. POSIX locks and the existing
    child run headers protect resume. Failures remain assigned to their phase;
    no replacement or adaptation is inferred from a failed generation attempt.
    """
    shard = curriculum_shard(plan, index)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".curriculum.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _check_manifest(plan, out)
        manifest = out / "curriculum-plan.json"
        if not manifest.exists():
            write_record(manifest, json.loads(plan.to_json()))
    return run_coverage_shard(
        curriculum_phase_plan(plan, shard.phase_index),
        shard.local_index,
        out / "phases" / f"{shard.phase_index:04d}",
        workers=workers,
        retry_failed=retry_failed,
    )


def inspect_curriculum(plan: CurriculumPlan, out: Path) -> dict[str, Any]:
    """Verify saved phase/shard custody; stop writers for a final snapshot."""
    _check_manifest(plan, out)
    root = out / "phases"
    if root.exists():
        expected = {f"{i:04d}" for i in range(len(plan.phases))}
        if any(not p.is_dir() or p.name not in expected for p in root.iterdir()):
            raise ValueError("unexpected curriculum phase output")
    phases: list[dict[str, Any]] = []
    totals: dict[str, int] = {}
    for index, phase in enumerate(plan.phases):
        report = inspect_coverage(curriculum_phase_plan(plan, index), root / f"{index:04d}")
        phases.append({"key": phase.key, "report": report})
        for key, value in report["totals"].items():
            totals[key] = totals.get(key, 0) + value
    return {
        "curriculum_id": plan.identity,
        "phases": phases,
        "totals": totals,
        "status": "COMPLETE" if totals["committed"] == totals["requested"] else "INCOMPLETE",
        "snapshot": "per-shard locked; stop writers for a final curriculum snapshot",
        "training_consumption": "NOT_MEASURED",
        "adaptive_feedback": "NOT_USED",
        "mechanism_diversity": "NOT_MEASURED",
    }


def load_curriculum_plan(path: Path) -> CurriculumPlan:
    from r0.modules.generation.lib.curriculum import curriculum_plan_from_json

    with path.open("rb") as source:
        document = source.read(16 * 1024**2 + 1)
    if len(document) > 16 * 1024**2:
        raise ValueError("curriculum document exceeds 16 MiB")
    return curriculum_plan_from_json(document.decode("utf-8"))

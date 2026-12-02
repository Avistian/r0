"""Bounded, stopped-shard observations and accounting; never an adaptive signal."""

import fcntl
import io
import json
import time
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.coverage import CoveragePlan, coverage_shard
from r0.modules.generation.lib.coverage_report import inspect_coverage_shard, pending_coverage_shard
from r0.modules.generation.lib.loading import load_group
from r0.modules.generation.lib.near_duplicates import near_duplicate_report
from r0.modules.generation.lib.task_agreement import task_agreement_report
from r0.modules.priors import TrainingTask


def inspect_coverage_pilot(
    plan: CoveragePlan,
    out: Path,
    shards: tuple[int, ...],
    *,
    max_tasks: int = 256,
    max_bytes: int = 64 * 1024**2,
) -> dict[str, Any]:
    """Audit all committed tasks in explicit finite shards under shared writer locks.

    Inputs are trusted local runner outputs, not arbitrary uploaded archives. No
    task is selected based on observed values or labels. Caps include requested
    slots and on-disk files before inspection, then expanded archive members before
    loading. Numeric/serialized estimates are not a process-RSS guarantee.
    """
    started = time.perf_counter()
    task_agreement_report((), max_tasks=max_tasks, max_bytes=max_bytes)
    if type(shards) is not tuple or any(type(i) is not int for i in shards):
        raise ValueError("pilot shards must be explicit integer indices")
    if len(set(shards)) != len(shards):
        raise ValueError("pilot shards must be unique")
    selected = [coverage_shard(plan, i) for i in shards]
    if sum(s.request.count for s in selected) > max_tasks:
        raise ValueError("pilot requested task limit exceeded; choose smaller shards")
    tasks: list[TrainingTask] = []
    coverage: list[dict[str, Any]] = []
    cells: Counter[str] = Counter()
    archives: list[dict[str, Any]] = []
    disk_bytes = expanded_bytes = 0
    missing: set[int] = set()
    with ExitStack() as stack:
        for index in shards:
            root = out / "shards" / f"{index:08d}"
            if not root.exists():
                missing.add(index)
                continue
            lock = stack.enter_context((root / ".writer.lock").open("r"))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("cannot audit an actively written pilot shard") from error
            for path in root.rglob("*"):
                if path.is_file():
                    disk_bytes += path.stat().st_size
                    if disk_bytes > max_bytes:
                        raise ValueError("pilot disk byte limit exceeded before inspection")
        for index, shard in zip(shards, selected, strict=True):
            if index in missing:
                coverage.append(pending_coverage_shard(plan, index))
                continue
            report = inspect_coverage_shard(plan, index, out)
            coverage.append(report)
            stratum = next(s for s in plan.strata if s.key == shard.stratum)
            root = out / "shards" / f"{index:08d}"
            for path in sorted(root.glob("groups/*/*/data-*.zip")):
                if not path.with_suffix(".json").exists():
                    continue
                with zipfile.ZipFile(path) as archive:
                    expanded_bytes += sum(member.file_size for member in archive.infolist())
                    if 9 * expanded_bytes > max_bytes:
                        raise ValueError("pilot expanded byte limit exceeded before loading")
                    # Locally emitted NPZ members use np.savez (uncompressed). Refuse
                    # nested compression that invalidates this conservative estimate.
                    for member in archive.infolist():
                        if member.filename.endswith(".npz"):
                            with zipfile.ZipFile(io.BytesIO(archive.read(member))) as arrays:
                                if any(
                                    a.compress_type != zipfile.ZIP_STORED for a in arrays.infolist()
                                ):
                                    raise ValueError(
                                        "pilot requires uncompressed local NPZ members"
                                    )
                before = len(tasks)
                for task in load_group(path):
                    if len(tasks) >= max_tasks:
                        raise ValueError("pilot task limit exceeded before retaining task")
                    tasks.append(task)
                    observed = {
                        "task_type": task.task_type,
                        "rows": len(task.inputs),
                        "features": task.inputs.shape[1],
                        "context_rows": len(task.context_indices),
                        "query_rows": len(task.query_indices),
                        "feature_kinds": [f.kind for f in task.feature_schema],
                        "declared_classes": len(task.classes),
                        "missing_cells": 0
                        if task.missing_mask is None
                        else int(task.missing_mask.sum()),
                    }
                    cells[
                        json.dumps(
                            {"tags": dict(stratum.tags), "observed": observed}, sort_keys=True
                        )
                    ] += 1
                archives.append({"path": str(path.relative_to(out)), "tasks": len(tasks) - before})
    return {
        "version": "coverage-pilot-v1",
        "plan_id": plan.identity,
        "shards": list(shards),
        "scope": "all committed tasks in selected finite shards; not a population estimate",
        "tasks": len(tasks),
        "coverage": coverage,
        "archives": archives,
        "joint_cells": [
            {**json.loads(key), "tasks": count} for key, count in sorted(cells.items())
        ],
        "agreement": task_agreement_report(tasks, max_tasks=max_tasks, max_bytes=max_bytes),
        "near_duplicates": near_duplicate_report(tasks, max_tasks=max_tasks, max_bytes=max_bytes),
        "disk_bytes": disk_bytes,
        "expanded_archive_bytes": expanded_bytes,
        "audit_seconds": time.perf_counter() - started,
        "generation_phase_costs": "NOT_MEASURED",
        "queued": "NOT_MEASURED",
        "consumed": "NOT_MEASURED",
        "equal_compute_comparison": "NOT_MEASURED",
        "downstream_benefit": "NOT_MEASURED",
    }

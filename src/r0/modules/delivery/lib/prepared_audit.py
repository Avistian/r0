"""Read-only scheduled identity and observed split-label evidence."""

import hashlib
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.prepared import open_prepared_inventory
from r0.modules.generation import load_group, task_matches_request
from r0.modules.priors import TrainingTask


def _coverage(task: TrainingTask) -> dict[str, Any]:
    if task.task_type == "regression":
        return {"status": "NOT_APPLICABLE"}
    labels = list(task.classes)
    targets = task.targets
    if not labels or not bool(torch.isfinite(targets).all()):
        raise ValueError("classification audit requires finite targets and declared classes")
    indices = targets.to(torch.int64)
    if not torch.equal(targets, indices) or bool(((indices < 0) | (indices >= len(labels))).any()):
        raise ValueError("classification audit target is outside declared classes")
    splits: dict[str, Any] = {}
    for name, rows in (("context", task.context_indices), ("query", task.query_indices)):
        counts = [int(value) for value in torch.bincount(indices[rows], minlength=len(labels))]
        splits[name] = {
            "counts": counts,
            "missing_classes": [
                label for label, count in zip(labels, counts, strict=True) if not count
            ],
        }
    complete = all(not split["missing_classes"] for split in splits.values())
    return {"status": "COMPLETE" if complete else "OBSERVED_GAPS", "classes": labels, **splits}


def audit_prepared_inventory(
    manifest: Manifest,
    out: Path,
    *,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
) -> dict[str, Any]:
    """Verify the complete finite schedule and report labels without filtering tasks.

    This writes nothing and consumes no training updates. Coverage gaps are
    observations, never rejection, replacement, or automatic learner acceptance.
    Keep the inventory immutable during the audit, as during consumption.
    """
    source = open_prepared_inventory(
        manifest,
        out,
        source_revision=source_revision,
        learner_identity=learner_identity,
        storage_bytes=storage_bytes,
    )
    rows: list[dict[str, Any]] = []
    try:
        for index, spec in enumerate(manifest.tasks):
            tasks = iter(load_group(out / "tasks" / (spec.identity + ".zip")))
            task = next(tasks, None)
            if (
                task is None
                or next(tasks, None) is not None
                or not task_matches_request(task, spec.request)
            ):
                raise ValueError("prepared inventory request mismatch")
            rows.append(
                {
                    "manifest_index": index,
                    "key": spec.identity,
                    "stratum": spec.stratum,
                    "requested_task_id": spec.request.start,
                    "source_task_id": task.source_task_id,
                    "episode_id": task.episode_id,
                    "task_type": task.task_type,
                    "context_rows": len(task.context_indices),
                    "query_rows": len(task.query_indices),
                    "label_coverage": _coverage(task),
                }
            )
    finally:
        source.close()
    scheduled = [spec.identity for spec in manifest.tasks]
    scheduled_set = set(scheduled)
    return {
        "version": "prepared-inventory-audit-v1",
        "status": "AUDITED",
        "scope": "Identity and observed labels only; not GPU supply or learner acceptance",
        "manifest_identity": manifest.identity,
        "source_revision": source_revision,
        "learner_identity": learner_identity,
        "inventory_receipt_sha256": hashlib.sha256(
            (out / "inventory.json").read_bytes()
        ).hexdigest(),
        "scheduled_keys": scheduled,
        "verified_keys": [row["key"] for row in rows],
        "scheduled_datasets": len(scheduled),
        "verified_datasets": len(rows),
        "unreferenced_archives": sorted(
            path.name for path in (out / "tasks").glob("*.zip") if path.stem not in scheduled_set
        ),
        "datasets_with_label_gaps": sum(
            row["label_coverage"]["status"] == "OBSERVED_GAPS" for row in rows
        ),
        "tasks": rows,
    }

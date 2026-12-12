"""Consume a CPU-audited replay without resampling recipes on a second host."""

import hashlib
import json
from pathlib import Path

from r0.modules.delivery import DeliverySource, Manifest, TaskSpec, open_prepared_inventory
from r0.modules.episodes import Episode


def open_audited_replay(
    manifest: Manifest,
    out: Path,
    *,
    audit_sha256: str,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
    prefetch: int = 2,
    batch_datasets: int = 1,
) -> DeliverySource:
    """The audit digest must come from the CPU function, outside the staged files."""
    raw = (out.parent / "inventory-audit.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit_sha256:
        raise ValueError("CPU audit digest mismatch")
    audit = json.loads(raw)
    receipt = (out / "inventory.json").read_bytes()
    keys = [spec.identity for spec in manifest.tasks]
    expected = {
        "version": "prepared-inventory-audit-v1",
        "status": "AUDITED",
        "manifest_identity": manifest.identity,
        "source_revision": source_revision,
        "learner_identity": learner_identity,
        "inventory_receipt_sha256": hashlib.sha256(receipt).hexdigest(),
        "scheduled_keys": keys,
        "verified_keys": keys,
        "scheduled_datasets": len(keys),
        "verified_datasets": len(keys),
    }
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("CPU audit does not bind this replay inventory")
    rows = audit["tasks"]
    if len(rows) != len(keys) or any(
        row["key"] != keys[i]
        or row["manifest_index"] != i
        or row["requested_task_id"] != manifest.tasks[i].request.start
        or row["stratum"] != manifest.tasks[i].stratum
        for i, row in enumerate(rows)
    ):
        raise ValueError("CPU audit task order mismatch")
    by_key = dict(zip(keys, rows, strict=True))
    files = json.loads(receipt)["files"]
    source = open_prepared_inventory(
        manifest,
        out,
        source_revision=source_revision,
        learner_identity=learner_identity,
        storage_bytes=storage_bytes,
        prefetch=prefetch,
        batch_datasets=batch_datasets,
    )

    def read(spec: TaskSpec) -> Episode:
        key = spec.identity
        for suffix in (".zip", ".json"):
            path = out / "tasks" / (key + suffix)
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != files[path.name]["sha256"]:
                    raise ValueError("CPU-audited replay file changed")
        task = source.store.get(key, touch=False)
        row = by_key[key]
        if (
            task is None
            or task.source_task_id != row["source_task_id"]
            or task.episode_id != row["episode_id"]
        ):
            raise ValueError("CPU-audited task identity mismatch")
        return task.episode()

    source.episode_reader = read
    return source

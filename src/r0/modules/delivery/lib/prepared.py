"""CPU-only inventory preparation and a read-only-generation consumption gate."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.report import read_events, write_json
from r0.modules.delivery.lib.source import DeliverySource
from r0.modules.generation import task_matches_request


def _identity(manifest: Manifest, source_revision: str, learner_identity: str) -> dict[str, str]:
    if not source_revision or not learner_identity:
        raise ValueError("source and learner identities are required")
    return {
        "version": "prepared-inventory-v1",
        "manifest_identity": manifest.identity,
        "source_revision": source_revision,
        "learner_identity": learner_identity,
    }


def _files(manifest: Manifest, out: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for spec in manifest.tasks:
        for suffix in (".zip", ".json"):
            path = out / "tasks" / (spec.identity + suffix)
            if not path.is_file():
                raise ValueError("missing prepared inventory file")
            with path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha}
    return files


def prepare_inventory(
    manifest: Manifest,
    out: Path,
    *,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
) -> dict[str, Any]:
    """Prepare a finite segment on a CPU allocation before renting the GPU.

    Resume reuses verified archives of the exact request. No failed task is
    replaced. The completion receipt is published only after every task matches.
    Caller identities must identify immutable source and model configuration.
    """
    started = time.monotonic()
    event_offset = len(read_events(out / "events.jsonl"))
    identity = _identity(manifest, source_revision, learner_identity)
    binding = out / "inventory-binding.json"
    if not binding.exists() and (out / "tasks").exists() and any((out / "tasks").iterdir()):
        raise ValueError("cannot adopt unbound inventory archives")
    if binding.exists() and json.loads(binding.read_text()) != identity:
        raise ValueError("prepared inventory identity mismatch")
    write_json(binding, identity)
    (out / "inventory.json").unlink(missing_ok=True)
    source = DeliverySource(
        manifest, out, mode="saved", cache_bytes=storage_bytes, storage_bytes=storage_bytes
    )
    try:
        source.prepare()
        for spec in manifest.tasks:
            task = source.store.get(spec.identity, touch=False)
            if task is None or not task_matches_request(task, spec.request):
                raise ValueError("prepared inventory request mismatch")
        files = _files(manifest, out)
        generated = [
            e for e in read_events(out / "events.jsonl")[event_offset:] if e["event"] == "accepted"
        ]
        per_family: dict[str, dict[str, Any]] = {}
        by_key = {spec.identity: spec.stratum for spec in manifest.tasks}
        for spec in manifest.tasks:
            row = per_family.setdefault(
                spec.stratum,
                {
                    "datasets": 0,
                    "stored_bytes": 0,
                    "generated_this_attempt": 0,
                    "generation_seconds": 0.0,
                    "max_stored_dataset_bytes": 0,
                },
            )
            size = sum(files[spec.identity + suffix]["bytes"] for suffix in (".zip", ".json"))
            row["datasets"] += 1
            row["stored_bytes"] += size
            row["max_stored_dataset_bytes"] = max(row["max_stored_dataset_bytes"], size)
        for event in generated:
            row = per_family[by_key[event["key"]]]
            row["generated_this_attempt"] += 1
            row["generation_seconds"] += event["seconds"]
        receipt = {
            **identity,
            "datasets": len(manifest.tasks),
            "bytes": sum(item["bytes"] for item in files.values()),
            "files": files,
            "preparation_seconds": time.monotonic() - started,
            "generated_this_attempt": len(generated),
            "per_family": per_family,
        }
        write_json(out / "inventory.json", receipt)
        return receipt
    finally:
        source.close()


def open_prepared_inventory(
    manifest: Manifest,
    out: Path,
    *,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
    prefetch: int = 2,
    batch_datasets: int = 1,
) -> DeliverySource:
    """Verify inventory before learner construction; never generate on a cache miss.

    This checks data readiness, not GPU speed or model memory qualification.
    Read/decode prefetch overlaps learner work within the bounded task queue.
    The inventory must remain immutable during consumption.
    """
    identity = _identity(manifest, source_revision, learner_identity)
    receipt_path = out / "inventory.json"
    if not receipt_path.is_file():
        raise ValueError("missing completed inventory receipt")
    receipt = json.loads(receipt_path.read_text())
    if any(receipt.get(key) != value for key, value in identity.items()):
        raise ValueError("prepared inventory identity mismatch")
    if receipt.get("datasets") != len(manifest.tasks) or receipt.get("files") != _files(
        manifest, out
    ):
        raise ValueError("prepared inventory content mismatch")
    source = DeliverySource(
        manifest,
        out,
        mode="saved",
        prepared_only=True,
        prefetch=prefetch,
        batch_datasets=batch_datasets,
        cache_bytes=storage_bytes,
        storage_bytes=storage_bytes,
    )
    source.prepare()
    return source


class SupplyMeasurements(Protocol):
    measurements: list[dict[str, float | int]]

    @property
    def identity(self) -> str: ...


def summarize_prepared_supply(
    source: SupplyMeasurements, *, warmup_updates: int = 2
) -> dict[str, Any]:
    """Measured read/preparation wait during actual updates; not GPU busy time.

    Reports only this process's acknowledged physical updates, including replay
    after a restore. Wall time includes gaps between measured updates. The caller
    separately records allocation/startup, verification and teardown costs.
    """
    if type(warmup_updates) is not int or warmup_updates < 0:
        raise ValueError("warmup update count must be nonnegative")
    measured = source.measurements[warmup_updates:]
    if not measured:
        return {"status": "INSUFFICIENT_EVIDENCE", "measured_updates": 0}
    seconds = measured[-1]["finished"] - measured[0]["started"]
    datasets = sum(row["datasets"] for row in measured)
    targets = sum(row["targets"] for row in measured)
    wait = sum(row["wait_seconds"] for row in measured)
    return {
        "status": "MEASURED",
        "source_identity": source.identity,
        "warmup_updates": warmup_updates,
        "measured_updates": len(measured),
        "datasets": datasets,
        "query_targets": targets,
        "seconds": seconds,
        "datasets_per_second": datasets / seconds,
        "query_targets_per_second": targets / seconds,
        "data_wait_seconds": wait,
        "data_wait_fraction": wait / seconds,
        "scope": "Prepared input wait includes archive decode, episode preparation and hashing; "
        "remaining wall time is not GPU busy time. Not a qualification verdict.",
    }

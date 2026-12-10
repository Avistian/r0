"""Measured, verified copies to a mounted filesystem; no storage-provider API."""

import fcntl
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.supervision import supervised


def copy_payload(source: Path, destination: Path, custody: dict[str, Any]) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "budget-custody.json", custody)
    start = time.monotonic()
    hashes: dict[str, str] = {}
    count = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if relative.parts[0] in (
            "transfers",
            "transfers.lock",
            "budget-custody.json",
            "transfer-receipt.json",
        ):
            continue
        if path.is_symlink():
            raise ValueError("evidence copy refuses symbolic links")
        if not path.is_file():
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = hashlib.sha256()
        with path.open("rb") as reader, target.open("xb") as writer:
            while block := reader.read(2**20):
                writer.write(block)
                expected.update(block)
                count += len(block)
        actual = hashlib.sha256()
        with target.open("rb") as reader:
            while block := reader.read(2**20):
                actual.update(block)
        if actual.digest() != expected.digest():
            raise ValueError(f"copied content mismatch: {relative}")
        hashes[str(relative)] = actual.hexdigest()
    result = {
        "status": "PASS",
        "bytes": count,
        "seconds": time.monotonic() - start,
        "sha256": hashes,
        "method": "mounted-filesystem copy and readback",
    }
    write_json(destination / "transfer-receipt.json", result)
    return result


def transfer_delivery_evidence(source: Path, destination: Path) -> dict[str, Any]:
    source, destination = source.resolve(), destination.resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination must be separate trees")
    if destination.exists():
        raise ValueError("destination already exists; preserve the earlier copy attempt")
    environment = json.loads((source / "environment.json").read_text())
    report = json.loads((source / "report.json").read_text())
    with (source / "transfers.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inherited = source / "budget-custody.json"
        prior: dict[str, Any] = json.loads(inherited.read_text()) if inherited.exists() else {}
        used = max(report["seconds"], prior.get("charged_seconds", 0))
        history: list[dict[str, Any]] = list(prior.get("transfers", []))
        for reservation in (source / "transfers").glob("*/reservation.json"):
            settlement = reservation.parent / "worker" / "supervision.json"
            record = (
                json.loads(settlement.read_text())
                if settlement.exists()
                else {
                    "seconds": json.loads(reservation.read_text())["reserved_seconds"],
                    "status": "UNSETTLED_RESERVED",
                }
            )
            used += record["seconds"]
            history.append(record)
        remaining = environment["max_seconds"] - used
        if remaining <= 0:
            raise ValueError("execution budget exhausted; no transfer allowance remains")
        attempt = source / "transfers" / uuid.uuid4().hex
        write_json(
            attempt / "reservation.json",
            {"reserved_seconds": remaining, "destination": str(destination)},
        )
        custody = {
            "charged_seconds": used + remaining,
            "max_seconds": environment["max_seconds"],
            "transfers": [*history, {"seconds": remaining, "status": "UNSETTLED_RESERVED"}],
        }
        result = supervised(
            {
                "action": "transfer",
                "source": str(source),
                "destination": str(destination),
                "custody": custody,
            },
            attempt / "worker",
            seconds=remaining,
            memory_gib=8,
            storage_bytes=5 * 2**30,
            root=source,
        )
        # Never claim durability if the copy process died, even if a partial tree exists.
        if result["status"] != "COMPLETED":
            raise ValueError(f"evidence transfer incomplete: {result['reason']}; retain attempt")
        # A lost parent ACK leaves the copied reservation fully charged, never reset.
        write_json(
            destination / "budget-custody.json",
            {
                "charged_seconds": used + result["seconds"],
                "max_seconds": environment["max_seconds"],
                "transfers": [*history, result],
            },
        )
        return result

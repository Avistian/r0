"""Durable rolling-run journal, kept outside the capped working inventory."""

import fcntl
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.compact import _occupied  # pyright: ignore[reportPrivateUsage]


def sync_ancestors(path: Path) -> None:
    # First creation must persist the directory's own name as well as contents.
    for directory in (path, *path.resolve().parents):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class RollingJournal:
    def __init__(self, out: Path, identity: str, binding: dict[str, Any]) -> None:
        self.out, self.identity, self.binding = out, identity, binding
        self.lock = threading.Lock()

    def emit(self, event: str, **values: Any) -> None:
        """Durable append-only evidence, separately budgeted from working input."""
        record = dict(
            event=event,
            time_ns=time.time_ns(),
            monotonic=time.monotonic(),
            source_identity=self.identity,
            binding=self.binding,
            **values,
        )
        path = self.out / "events.jsonl"
        with self.lock, path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        sync_ancestors(self.out)


def write_ledger(out: Path, ledger: dict[str, Any], metadata_bytes: int, storage_bytes: int) -> int:
    """Publish the durable boundary before reclamation; include staging in peak."""
    encoded = json.dumps(ledger, sort_keys=True, allow_nan=False).encode()
    if 2 * len(encoded) > metadata_bytes:
        raise ValueError("rolling metadata reserve exhausted")
    peak = _occupied(out) + len(encoded)
    if peak > storage_bytes:
        raise ValueError("rolling storage allowance exhausted by metadata")
    path = out / "rolling.pending"
    with path.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    path.replace(out / "rolling.json")
    sync_ancestors(out)
    return max(peak, _occupied(out))

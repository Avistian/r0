"""Campaign-wide shared writer leases and exclusive terminal snapshots."""

import fcntl
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.manifest_identity import same_manifest_document


@contextmanager
def coverage_writer(out: Path, document: str) -> Generator[None]:
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".coverage.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        path = out / "coverage-plan.json"
        if not path.exists():
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                write_record(path, json.loads(document))
            fcntl.flock(lock, fcntl.LOCK_SH)
        if path.stat().st_size > 8 * 1024**2 or not same_manifest_document(
            path.read_text(), document
        ):
            raise ValueError("coverage output belongs to a different plan")
        if (out / "coverage-seal.json").exists():
            raise ValueError("sealed coverage output cannot generate or retry tasks")
        # Keep the shared lease through the guarded worker. A seal cannot race a
        # new shard into existence after inspecting the existing shard list.
        yield

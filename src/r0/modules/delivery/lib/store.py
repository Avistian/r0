"""Receipt-verified archives with explicit LRU eviction and storage accounting."""

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

from r0.modules.delivery.lib.events import Events, content_digest
from r0.modules.delivery.lib.report import write_json
from r0.modules.generation import GroupLimitError, load_group, save_group
from r0.modules.priors import TrainingTask


class TaskStore:
    def __init__(
        self,
        path: Path,
        events: Events,
        *,
        compression: str,
        allowance: int,
        storage: int,
        evict: bool,
    ) -> None:
        if compression not in ("stored", "deflate") or not 0 <= allowance <= storage:
            raise ValueError("invalid compression or cache/storage allowance")
        self.path, self.events = path, events
        self.compression, self.allowance, self.storage = compression, allowance, storage
        self.evict = evict
        self.entries: OrderedDict[str, int] = OrderedDict()
        path.mkdir(parents=True, exist_ok=True)
        for archive in sorted(path.glob("*.zip")):
            # Never silently regenerate corrupt or incomplete retained artifacts.
            list(load_group(archive))
            self.entries[archive.stem] = (
                archive.stat().st_size + archive.with_suffix(".json").stat().st_size
            )
        order_path = path / "lru.json"
        if order_path.exists():
            order: list[str] = json.loads(order_path.read_text())
            if type(order) is not list or any(type(key) is not str for key in order):
                raise ValueError("invalid retained LRU order")
            # Completed archives newer than the last atomic order write are newest.
            for key in [*order, *(k for k in self.entries if k not in order)]:
                if key in self.entries:
                    self.entries.move_to_end(key)
        if sum(self.entries.values()) > allowance:
            raise ValueError("retained archives exceed current allowance")

    def get(self, key: str, *, touch: bool = True) -> TrainingTask | None:
        if key not in self.entries:
            return None
        start, cpu = time.monotonic(), time.thread_time()
        (task,) = load_group(self.path / f"{key}.zip")
        if touch:
            self.entries.move_to_end(key)
            write_json(self.path / "lru.json", list(self.entries))
        self.events.emit(
            "read",
            key=key,
            seconds=time.monotonic() - start,
            cpu_seconds=time.thread_time() - cpu,
            bytes=self.entries[key],
        )
        return task

    def put(self, key: str, task: TrainingTask) -> bool:
        if key in self.entries:
            self.entries.move_to_end(key)
            write_json(self.path / "lru.json", list(self.entries))
            return True
        start, cpu = time.monotonic(), time.thread_time()
        # Reserve staging capacity before touching disk; count staging in the cap.
        free = self.storage - sum(self.entries.values())
        limit = min(free - 4096, self.allowance - 4096)
        if limit < 4096:
            return self._refuse(key, "no staging capacity", start, cpu)
        pending = self.path / f"{key}.pending.zip"
        try:
            receipt = save_group(
                pending,
                [(json.loads(task.recipe_json)["task_id"], task)],
                max_bytes=limit,
                compression=self.compression,
            )
        except GroupLimitError as error:
            self.events.emit(
                "serialization_refused",
                key=key,
                error=str(error),
                seconds=time.monotonic() - start,
                cpu_seconds=time.thread_time() - cpu,
                partial_bytes=pending.stat().st_size,
                partial_sha256=hashlib.sha256(pending.read_bytes()).hexdigest(),
            )
            pending.unlink()
            return self._refuse(key, "task exceeds allowance", start, cpu)
        except ValueError as error:
            self.events.emit(
                "serialization_refused",
                key=key,
                error=str(error),
                seconds=time.monotonic() - start,
                cpu_seconds=time.thread_time() - cpu,
            )
            # Partial artifact remains evidence until the owning run is archived.
            raise
        size = pending.stat().st_size + pending.with_suffix(".json").stat().st_size
        if size > self.allowance:
            return self._refuse(key, "task exceeds allowance", start, cpu)
        while sum(self.entries.values()) + size > self.allowance:
            if not self.evict:
                raise ValueError("precomputed working set exceeds storage allowance")
            victim, count = self.entries.popitem(last=False)
            (self.path / f"{victim}.zip").unlink()
            (self.path / f"{victim}.json").unlink()
            self.events.emit("evicted", key=victim, bytes=count)
        pending.rename(self.path / f"{key}.zip")
        pending.with_suffix(".json").rename(self.path / f"{key}.json")
        self.entries[key] = size
        write_json(self.path / "lru.json", list(self.entries))
        self.events.emit(
            "written",
            key=key,
            seconds=time.monotonic() - start,
            cpu_seconds=time.thread_time() - cpu,
            bytes=size,
            storage_bytes=sum(self.entries.values()),
            sha256=receipt.sha256,
            content=content_digest(task),
        )
        return True

    def _refuse(self, key: str, reason: str, start: float, cpu: float) -> bool:
        self.events.emit(
            "cache_refused",
            key=key,
            reason=reason,
            seconds=time.monotonic() - start,
            cpu_seconds=time.thread_time() - cpu,
        )
        if not self.evict:
            raise ValueError(reason)
        return False

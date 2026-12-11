"""Batched acknowledgement and bounded prefetch for an explicitly owned generator."""

import hashlib
import json
import queue
import threading
import time
from typing import Protocol, Self, cast

from r0.modules.episodes import Episode
from r0.modules.priors import TrainingTask


class TaskGenerator(Protocol):
    @property
    def identity(self) -> str: ...
    @property
    def count(self) -> int: ...
    @property
    def estimated_task_bytes(self) -> int: ...
    def generate_batch(self, start: int, count: int) -> tuple[TrainingTask, ...]: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...


class TabICLv2TaskSource:
    """Owns generator lifecycle; only successful optimizer acknowledgement advances."""

    def __init__(
        self,
        generator: TaskGenerator,
        *,
        batch_size: int = 8,
        prefetch_batches: int = 2,
        max_buffer_bytes: int = 1024**3,
    ) -> None:
        try:
            if any(
                type(n) is not int or n < 1
                for n in (
                    batch_size,
                    prefetch_batches,
                    max_buffer_bytes,
                    generator.count,
                    generator.estimated_task_bytes,
                )
            ):
                raise ValueError("batch, prefetch and memory bounds must be positive integers")
            if (
                prefetch_batches + 2
            ) * batch_size * generator.estimated_task_bytes > max_buffer_bytes:
                raise ValueError("declared pending/prefetch batches exceed buffer memory budget")
        except Exception:
            generator.close()
            raise
        self.generator, self.batch_size = generator, batch_size
        self._identity = hashlib.sha256(
            json.dumps(
                {
                    "version": "tabicl-task-source-v1",
                    "generator": generator.identity,
                    "batch_size": batch_size,
                    "prefetch_batches": prefetch_batches,
                    "max_buffer_bytes": max_buffer_bytes,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._queue: queue.Queue[tuple[TrainingTask, ...] | Exception | None] = queue.Queue(
            maxsize=prefetch_batches
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._position = 0
        self._pending: tuple[Episode, ...] | None = None
        self._expected_pending: tuple[str, ...] | None = None
        self._closed = False
        self._failure: Exception | None = None

    @property
    def identity(self) -> str:
        return self._identity

    def _put(self, item: tuple[TrainingTask, ...] | Exception | None) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return
            except queue.Full:
                pass

    def _produce(self, start: int) -> None:
        try:
            while start < self.generator.count and not self._stop.is_set():
                count = min(self.batch_size, self.generator.count - start)
                batch = self.generator.generate_batch(start, count)
                if len(batch) != count:
                    raise ValueError("generator returned an incomplete source batch")
                self._put(batch)
                start += count
            self._put(None)
        except Exception as error:
            self._put(error)

    def next_batch(self) -> tuple[Episode, ...]:
        if self._closed:
            raise RuntimeError("official task source is closed")
        if self._failure is not None:
            raise self._failure
        if self._pending is not None:
            return self._pending
        if self._position >= self.generator.count:
            raise StopIteration("official finite source exhausted")
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._produce, args=(self._position,), daemon=True
            )
            self._thread.start()
        try:
            batch = self._queue.get()
            if isinstance(batch, Exception):
                raise batch
            if batch is None:
                raise StopIteration("official finite source exhausted")
            episodes = tuple(task.episode() for task in batch)
            if (
                self._expected_pending is not None
                and tuple(episode.episode_id for episode in episodes) != self._expected_pending
            ):
                raise ValueError("regenerated pending batch differs from checkpoint identity")
        except Exception as error:
            self._failure = error
            raise
        self._expected_pending = None
        self._pending = episodes
        return episodes

    def acknowledge(self) -> None:
        if self._pending is None or self._closed:
            raise ValueError("no pending batch to acknowledge")
        self._position += len(self._pending)
        self._pending = None

    def state_dict(self) -> dict[str, object]:
        pending = (
            tuple(episode.episode_id for episode in self._pending)
            if self._pending is not None
            else self._expected_pending
        )
        return {
            "version": "tabicl-task-source-v1",
            "identity": self.identity,
            "position": self._position,
            "pending": None if pending is None else list(pending),
        }

    def _stop_pipeline(self) -> None:
        self._stop.set()
        if self._thread is not None:
            deadline = time.monotonic() + 5
            while self._thread.is_alive() and time.monotonic() < deadline:
                self.generator.cancel()
                self._thread.join(timeout=0.05)
            if self._thread.is_alive():
                raise RuntimeError("official producer did not stop within cleanup deadline")
        self._thread = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def restore(self, state: dict[str, object]) -> None:
        position, pending = state.get("position"), state.get("pending")
        if (
            self._closed
            or set(state) != {"version", "identity", "position", "pending"}
            or state.get("version") != "tabicl-task-source-v1"
            or state.get("identity") != self.identity
            or type(position) is not int
            or not 0 <= position <= self.generator.count
            or (position != self.generator.count and position % self.batch_size != 0)
        ):
            raise ValueError("incompatible official source checkpoint")
        if pending is not None and (
            type(pending) is not list
            or len(cast(list[object], pending))
            != min(self.batch_size, self.generator.count - position)
            or not pending
            or any(type(value) is not str for value in cast(list[object], pending))
        ):
            raise ValueError("invalid pending checkpoint batch")
        self._stop_pipeline()
        self._position, self._pending = position, None
        self._expected_pending = None if pending is None else tuple(cast(list[str], pending))
        self._stop = threading.Event()
        self._failure = None

    def close(self) -> None:
        self._closed = True
        try:
            self._stop_pipeline()
        finally:
            self.generator.close()
            self._pending = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

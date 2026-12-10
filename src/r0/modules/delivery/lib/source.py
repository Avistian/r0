"""Ordered bounded prefetch with an acknowledged cursor shared with the trainer."""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from r0.modules.delivery.lib.contracts import Manifest, TaskSpec, digest
from r0.modules.delivery.lib.events import Events, content_digest
from r0.modules.delivery.lib.store import TaskStore
from r0.modules.episodes import Episode
from r0.modules.generation import generate_requested_task, task_matches_request
from r0.modules.priors import TrainingTask


class DeliverySource:
    def __init__(
        self,
        manifest: Manifest,
        out: Path,
        *,
        workers: int = 1,
        prefetch: int = 1,
        passes: int = 1,
        mode: str = "stream",
        compression: str = "stored",
        cache_bytes: int = 2**30,
        storage_bytes: int = 5 * 2**30,
        ready: Callable[[], None] | None = None,
    ) -> None:
        if workers not in (1, 2, 4) or prefetch not in (1, 2, 4, 16) or passes not in (1, 2, 4):
            raise ValueError("unsupported worker, prefetch or reuse setting")
        self.manifest, self.passes = manifest, passes
        self.workers, self.prefetch = workers, prefetch
        self.events = Events(out / "events.jsonl")
        if mode not in ("stream", "saved", "cache"):
            raise ValueError("unknown delivery mode")
        self.ready = ready
        self.mode = mode
        self.store = TaskStore(
            out / "tasks",
            self.events,
            compression=compression,
            allowance=cache_bytes,
            storage=storage_bytes,
            evict=mode == "cache",
        )
        self.prepared = False
        self.cursor = self.submitted = 0
        self.pending: tuple[TaskSpec, TrainingTask] | None = None
        self.waiting: deque[tuple[TaskSpec, Future[TrainingTask]]] = deque()
        self.pool: ThreadPoolExecutor | None = None
        self.closed = False
        self.last_wait = 0.0

    @property
    def identity(self) -> str:
        return digest({"manifest": self.manifest.identity, "passes": self.passes})

    def _generate(self, spec: TaskSpec, exposure: int) -> TrainingTask:
        start, cpu = time.monotonic(), time.thread_time()
        self.events.emit("proposed", key=spec.identity, exposure=exposure, stratum=spec.stratum)
        try:
            item = generate_requested_task(spec.request, spec.request.start)
            if not item.training_eligible:
                raise ValueError("source refused training eligibility")
            task = item.task
            self.events.emit(
                "accepted",
                key=spec.identity,
                exposure=exposure,
                task_id=task.source_task_id,
                content=content_digest(task),
                seconds=time.monotonic() - start,
                cpu_seconds=time.thread_time() - cpu,
            )
            return task
        except Exception as error:
            self.events.emit(
                "rejected",
                key=spec.identity,
                exposure=exposure,
                error=str(error),
                seconds=time.monotonic() - start,
                cpu_seconds=time.thread_time() - cpu,
            )
            raise

    def prepare(self) -> None:
        if self.prepared:
            return
        if self.mode == "saved":
            for i, spec in enumerate(self.manifest.tasks):
                if self.store.get(spec.identity) is None:
                    self.store.put(spec.identity, self._generate(spec, i))
        self.prepared = True

    def _fill(self) -> None:
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.workers)
        # Do not speculate across reuse boundaries before first-pass cache writes.
        total = min(
            len(self.manifest.tasks) * self.passes,
            (self.cursor // len(self.manifest.tasks) + 1) * len(self.manifest.tasks),
        )
        while (
            len(self.waiting) + int(self.pending is not None) < self.prefetch
            and self.submitted < total
        ):
            spec = self.manifest.tasks[self.submitted % len(self.manifest.tasks)]
            saved = self.store.get(spec.identity, touch=False) if self.mode != "stream" else None
            if saved is not None:
                future: Future[TrainingTask] = Future()
                future.set_result(saved)
            elif self.mode == "saved":
                raise ValueError("missing precomputed task; prepare first")
            else:
                future = self.pool.submit(self._generate, spec, self.submitted)
            self.waiting.append((spec, future))
            self.events.emit("queued", key=spec.identity, exposure=self.submitted)
            self.submitted += 1

    def next_batch(self) -> tuple[Episode, ...]:
        if self.closed or self.pending is not None:
            raise ValueError("source closed or batch awaiting acknowledgement")
        if self.cursor >= len(self.manifest.tasks) * self.passes:
            raise StopIteration
        start = time.monotonic()
        self.prepare()
        self._fill()
        spec, future = self.waiting.popleft()
        task = future.result()
        if not task_matches_request(task, spec.request):
            raise ValueError("retained task differs from the scheduled request")
        if self.mode == "cache":
            self.store.put(spec.identity, task)
        self.pending = (spec, task)
        episode = task.episode()
        content = content_digest(task)
        self.last_wait = time.monotonic() - start
        self.events.emit(
            "delivered",
            key=spec.identity,
            exposure=self.cursor,
            task_id=task.source_task_id,
            episode_id=episode.episode_id,
            content=content,
            stratum=spec.stratum,
            rows=len(task.inputs),
            features=task.inputs.shape[1],
            context=len(task.context_indices),
            targets=len(task.query_indices),
            wait_seconds=self.last_wait,
        )
        if self.ready is not None:
            self.ready()
        return (episode,)

    def acknowledge(self) -> None:
        if self.pending is None:
            raise ValueError("no pending task to acknowledge")
        spec, task = self.pending
        self.events.emit(
            "consumed",
            key=spec.identity,
            exposure=self.cursor,
            task_id=task.source_task_id,
            targets=len(task.query_indices),
        )
        self.cursor += 1
        self.pending = None

    def state_dict(self) -> dict[str, object]:
        return {"identity": self.identity, "cursor": self.cursor}

    def restore(self, state: dict[str, object]) -> None:
        cursor = state.get("cursor")
        if (
            state.get("identity") != self.identity
            or type(cursor) is not int
            or not 0 <= cursor <= len(self.manifest.tasks) * self.passes
        ):
            raise ValueError("source checkpoint identity or cursor mismatch")
        self.close()
        self.closed = False
        self.pool = None
        self.cursor = self.submitted = cursor
        self.events.emit("restored", cursor=cursor, workers=self.workers)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for spec, future in self.waiting:
            self.events.emit("unconsumed", key=spec.identity, cancelled=future.cancel())
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.waiting.clear()
        self.pending = None

"""Ordered bounded prefetch with an acknowledged cursor shared with the trainer."""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from r0.modules.delivery.lib.contracts import Manifest, TaskSpec, digest
from r0.modules.delivery.lib.events import Events, content_digest
from r0.modules.delivery.lib.mixture import PreparedEntry, PreparedSchedule, schedule
from r0.modules.delivery.lib.store import TaskStore
from r0.modules.episodes import CompactEpisode, Episode
from r0.modules.generation import generate_requested_task, task_matches_request
from r0.modules.priors import TrainingTask


class DeliverySource:
    def __init__(
        self,
        manifest: Manifest | PreparedSchedule,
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
        prepared_only: bool = False,
        batch_datasets: int = 1,
        episode_reader: Callable[[TaskSpec], Episode | CompactEpisode] | None = None,
    ) -> None:
        if workers not in (1, 2, 4) or prefetch not in (1, 2, 4, 16) or passes not in (1, 2, 4):
            raise ValueError("unsupported worker, prefetch or reuse setting")
        if type(batch_datasets) is not int or batch_datasets < 1:
            raise ValueError("batch_datasets must be positive")
        if len(manifest.tasks) % batch_datasets:
            raise ValueError("manifest must contain complete dataset batches")
        self.batch_datasets = batch_datasets
        self.manifest, self.passes = manifest, passes
        self.workers, self.prefetch = workers, prefetch
        self.events = Events(out / "events.jsonl")
        if mode not in ("stream", "saved", "cache"):
            raise ValueError("unknown delivery mode")
        if isinstance(manifest, PreparedSchedule) and (
            not prepared_only or episode_reader is not None
        ):
            raise ValueError("prepared mixture requires its own saved reader")
        if prepared_only and mode != "saved":
            raise ValueError("prepared-only consumption requires saved mode")
        if episode_reader is not None and not prepared_only:
            raise ValueError("episode reader requires prepared-only consumption")
        self.episode_reader = episode_reader
        self.prepared_only = prepared_only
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
        self.pending: list[tuple[TaskSpec | PreparedEntry, Episode | CompactEpisode]] | None = None
        self.waiting: deque[
            tuple[TaskSpec | PreparedEntry, Future[TrainingTask | Episode | CompactEpisode]]
        ] = deque()
        self.pool: ThreadPoolExecutor | None = None
        self.closed = False
        self.last_wait = 0.0
        self.batch_started = 0.0
        self.measurements: list[dict[str, float | int]] = []

    @property
    def identity(self) -> str:
        return digest(
            {
                "manifest": self.manifest.identity,
                "passes": self.passes,
                **({"batch_datasets": self.batch_datasets} if self.batch_datasets != 1 else {}),
            }
        )

    def _generate(self, spec: TaskSpec | PreparedEntry, exposure: int) -> TrainingTask:
        if isinstance(spec, PreparedEntry):
            raise ValueError("no generation for prepared tasks")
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
            error.add_note(
                f"Synthetic request: family={spec.stratum}, seed={spec.request.seed}, "
                f"task_index={spec.request.start}, request_identity={spec.identity}"
            )
            self.events.emit(
                "rejected",
                key=spec.identity,
                exposure=exposure,
                error=str(error),
                seconds=time.monotonic() - start,
                cpu_seconds=time.thread_time() - cpu,
            )
            raise

    def _read_prepared(
        self, spec: TaskSpec | PreparedEntry
    ) -> TrainingTask | Episode | CompactEpisode:
        if isinstance(spec, PreparedEntry):
            return spec.read()
        if self.episode_reader is not None:
            return self.episode_reader(spec)
        task = self.store.get(spec.identity, touch=False)
        if task is None:
            raise ValueError("missing prepared inventory; generation is disabled")
        return task

    def prepare(self) -> None:
        if self.prepared:
            return
        if self.prepared_only:
            if (
                not isinstance(self.manifest, PreparedSchedule)
                and self.episode_reader is None
                and any(spec.identity not in self.store.entries for spec in self.manifest.tasks)
            ):
                raise ValueError("missing prepared inventory; generation is disabled")
            self.prepared = True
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
            len(self.waiting) + len(self.pending or []) < self.prefetch * self.batch_datasets
            and self.submitted < total
        ):
            spec = self.manifest.tasks[self.submitted % len(self.manifest.tasks)]
            if self.prepared_only:
                self.waiting.append((spec, self.pool.submit(self._read_prepared, spec)))
                self.events.emit("queued", key=spec.identity, exposure=self.submitted)
                self.submitted += 1
                continue
            saved = self.store.get(spec.identity, touch=False) if self.mode != "stream" else None
            if saved is not None:
                future: Future[TrainingTask | Episode | CompactEpisode] = Future()
                future.set_result(saved)
            elif self.mode == "saved":
                raise ValueError("missing precomputed task; prepare first")
            else:
                future = self.pool.submit(self._generate, spec, self.submitted)
            self.waiting.append((spec, future))
            self.events.emit("queued", key=spec.identity, exposure=self.submitted)
            self.submitted += 1

    def next_batch(self) -> tuple[Episode | CompactEpisode, ...]:
        if self.closed or self.pending is not None:
            raise ValueError("source closed or batch awaiting acknowledgement")
        if self.cursor >= len(self.manifest.tasks) * self.passes:
            raise StopIteration
        start = time.monotonic()
        self.prepare()
        self._fill()
        pending: list[tuple[TaskSpec | PreparedEntry, Episode | CompactEpisode]] = []
        episodes: list[Episode | CompactEpisode] = []
        for offset in range(self.batch_datasets):
            spec, future = self.waiting.popleft()
            task = future.result()
            if isinstance(task, (Episode, CompactEpisode)):
                episode, content = task, None
            else:
                if isinstance(spec, PreparedEntry) or not task_matches_request(task, spec.request):
                    raise ValueError("retained task differs from the scheduled request")
                if self.mode == "cache":
                    self.store.put(spec.identity, task)
                episode, content = task.episode(), content_digest(task)
            pending.append((spec, episode))
            episodes.append(episode)
            self.events.emit(
                "delivered",
                key=spec.identity,
                exposure=self.cursor + offset,
                task_id=task.source_task_id,
                episode_id=episode.episode_id,
                content=content,
                stratum=spec.stratum,
                rows=episode.row_count,
                features=len(episode.features),
                context=episode.context_count,
                targets=len(episode.query_ids),
                wait_seconds=time.monotonic() - start,
            )
        self.pending = pending
        self.batch_started = start
        self.last_wait = time.monotonic() - start
        # Refill while the learner computes; pending + queued remains bounded.
        if self.prepared_only:
            self._fill()
        if self.ready is not None:
            self.ready()
        return tuple(episodes)

    def acknowledge(self) -> None:
        if self.pending is None:
            raise ValueError("no pending task to acknowledge")
        record = {
            "started": self.batch_started,
            "finished": time.monotonic(),
            "wait_seconds": self.last_wait,
            "datasets": len(self.pending),
            "targets": sum(len(task.query_ids) for _, task in self.pending),
        }
        self.measurements.append(record)
        self.events.emit("batch_consumed", **record)
        for spec, task in self.pending:
            self.events.emit(
                "consumed",
                key=spec.identity,
                exposure=self.cursor,
                task_id=task.source_task_id,
                targets=len(task.query_ids),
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
            or cursor % self.batch_datasets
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


def open_prepared_mixture(
    folder: Path,
    *,
    schedule_sha256: str,
    recipe_sha256: str,
    consumption_out: Path,
    storage_bytes: int,
    workers: int = 1,
    prefetch: int = 2,
    batch_datasets: int = 1,
    task_limit: int | None = None,
    preverify: bool = True,
    progress: Callable[[str], None] | None = None,
) -> DeliverySource:
    """Open a pinned schedule. With preverify=False, check payloads only on read."""
    if consumption_out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("consumption evidence must be outside the mixture")
    if type(workers) is not int or workers not in (1, 2, 4):
        raise ValueError("unsupported worker count")
    if type(preverify) is not bool:
        raise ValueError("preverify must be boolean")
    if preverify and progress is not None:
        progress("stage=verification checking schedule and directory")
    manifest = schedule(
        folder,
        schedule_sha256,
        recipe_sha256,
        storage_bytes,
        task_limit=task_limit,
        preverify=preverify,
        workers=workers,
        progress=progress,
    )
    return DeliverySource(
        manifest,
        consumption_out,
        mode="saved",
        prepared_only=True,
        workers=workers,
        prefetch=prefetch,
        batch_datasets=batch_datasets,
    )

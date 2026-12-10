"""Bounded fresh-task production and a resident-data throughput reference."""

import multiprocessing
import pickle
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from r0.modules.delivery.lib.contracts import Manifest, TaskSpec, digest
from r0.modules.delivery.lib.events import Events
from r0.modules.delivery.lib.supply_generation import Generated, generate, initialize_producer
from r0.modules.episodes import Episode
from r0.modules.priors import TrainingTask


class SupplySource:
    def __init__(
        self,
        manifest: Manifest,
        out: Path,
        *,
        mode: str,
        workers: int,
        prefetch: int,
        batch_size: int = 1,
        backend: str = "threads",
        ready: Callable[[], None] | None = None,
    ) -> None:
        if (
            mode not in ("resident", "stream")
            or workers not in (1, 2, 4)
            or prefetch not in (1, 4, 16)
        ):
            raise ValueError("unsupported supply condition")
        if type(batch_size) is not int or not 1 <= batch_size <= 256:
            raise ValueError("dataset batch size must be 1..256")
        if backend not in ("threads", "processes"):
            raise ValueError("unsupported generation backend")
        self.backend = backend
        self.batch_size = batch_size
        self.pool_size = ((batch_size + len(manifest.tasks) - 1) // len(manifest.tasks)) * len(
            manifest.tasks
        )
        self.manifest, self.mode, self.workers, self.prefetch = manifest, mode, workers, prefetch
        self.events = Events(out / "supply-events.jsonl")
        self.pool = (
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_producer,
            )
            if backend == "processes" and mode == "stream"
            else ThreadPoolExecutor(max_workers=workers)
        )
        self.waiting: deque[tuple[int, TaskSpec, Future[Generated]]] = deque()
        self.resident: list[TrainingTask] = []
        self.cursor = self.submitted = self.peak_inflight = 0
        self.pending = False
        self.last_wait = self.ready_at = 0.0
        self.last_targets = 0
        self.closed = False
        self.producer_errors: list[BaseException] = []
        self.ready = ready

    @property
    def identity(self) -> str:
        return digest({"manifest": self.manifest.identity, "fresh": self.mode == "stream"})

    def spec(self, index: int) -> TaskSpec:
        template = self.manifest.tasks[index % len(self.manifest.tasks)]
        return replace(template, request=replace(template.request, start=index))

    def record_generated(self, result: Generated) -> None:
        self.events.emit("generated", **result.event, received=time.monotonic())

    def completed(self, future: Future[Generated]) -> None:
        if future.cancelled():
            return
        try:
            self.record_generated(future.result())
        except BaseException as error:
            self.producer_errors.append(error)

    def prepare(self) -> None:
        if self.mode == "resident" and not self.resident:
            for i in range(self.pool_size):
                result = generate(i, self.spec(i))
                self.record_generated(result)
                assert isinstance(result.payload, TrainingTask)
                self.resident.append(result.payload)

    def next_batch(self) -> tuple[Episode, ...]:
        if self.closed or self.pending:
            raise ValueError("source closed or awaiting acknowledgement")
        start = time.monotonic()
        self.prepare()
        if self.mode == "stream":
            while len(self.waiting) < self.prefetch * self.batch_size:
                index = self.submitted
                spec = self.spec(index)
                future = self.pool.submit(generate, index, spec, self.backend == "processes")
                future.add_done_callback(self.completed)
                self.waiting.append((index, spec, future))
                self.submitted += 1
                self.events.emit("queued", index=index, inflight=len(self.waiting))
            self.peak_inflight = max(self.peak_inflight, len(self.waiting))
        retrieval = decode = conversion = 0.0
        episodes: list[Episode] = []
        for offset in range(self.batch_size):
            if self.mode == "resident":
                index = (self.cursor + offset) % len(self.resident)
                spec, task = self.spec(index), self.resident[index]
            else:
                index, spec, future = self.waiting.popleft()
                if index != self.cursor + offset:
                    raise ValueError("out-of-order generation")
                before = time.monotonic()
                result = future.result()
                retrieval += time.monotonic() - before
                before = time.monotonic()
                task = (
                    pickle.loads(result.payload)
                    if isinstance(result.payload, bytes)
                    else result.payload
                )
                decode += time.monotonic() - before
            before = time.monotonic()
            episode = task.episode()
            conversion += time.monotonic() - before
            episodes.append(episode)
            self.events.emit(
                "delivered",
                index=self.cursor + offset,
                key=spec.identity,
                task_id=task.source_task_id,
                episode_id=episode.episode_id,
                targets=len(episode.queries),
                stratum=spec.stratum,
            )
        self.pending = True
        self.last_targets = sum(len(e.queries) for e in episodes)
        self.ready_at = time.monotonic()
        self.last_wait = self.ready_at - start
        self.last_stages = dict(
            retrieval_seconds=retrieval,
            deserialization_seconds=decode,
            episode_seconds=conversion,
            scheduling_logging_seconds=max(0.0, self.last_wait - retrieval - decode - conversion),
        )
        if self.ready is not None:
            self.ready()
        return tuple(episodes)

    def acknowledge(self) -> None:
        if not self.pending:
            raise ValueError("no pending task")
        for offset in range(self.batch_size):
            self.events.emit("acknowledged", index=self.cursor + offset)
        self.pending = False
        self.cursor += self.batch_size

    def state_dict(self) -> dict[str, object]:
        return {"identity": self.identity, "cursor": self.cursor}

    def restore(self, state: dict[str, object]) -> None:
        # Capacity measurements start in fresh workers; they are not resumed training runs.
        raise ValueError("supply measurement cannot resume; preserve the incomplete attempt")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.producer_errors:
                raise self.producer_errors[0]

"""Bounded fresh-task production and a resident-data throughput reference."""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from r0.modules.delivery.lib.contracts import Manifest, TaskSpec, digest
from r0.modules.delivery.lib.events import Events, content_digest
from r0.modules.episodes import Episode
from r0.modules.generation import generate_requested_task, task_matches_request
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
        self.batch_size = batch_size
        self.pool_size = ((batch_size + len(manifest.tasks) - 1) // len(manifest.tasks)) * len(
            manifest.tasks
        )
        self.manifest, self.mode, self.workers, self.prefetch = manifest, mode, workers, prefetch
        self.events = Events(out / "supply-events.jsonl")
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.waiting: deque[tuple[int, TaskSpec, Future[TrainingTask]]] = deque()
        self.resident: list[TrainingTask] = []
        self.cursor = self.submitted = self.peak_inflight = 0
        self.pending = False
        self.last_wait = self.ready_at = 0.0
        self.last_targets = 0
        self.closed = False
        self.ready = ready

    @property
    def identity(self) -> str:
        return digest({"manifest": self.manifest.identity, "fresh": self.mode == "stream"})

    def spec(self, index: int) -> TaskSpec:
        template = self.manifest.tasks[index % len(self.manifest.tasks)]
        return replace(template, request=replace(template.request, start=index))

    def generate(self, index: int, spec: TaskSpec) -> TrainingTask:
        start, cpu = time.monotonic(), time.thread_time()
        item = generate_requested_task(spec.request, spec.request.start)
        if not item.training_eligible or not task_matches_request(item.task, spec.request):
            raise ValueError("generated task violates its request")
        content = content_digest(item.task)
        self.events.emit(
            "generated",
            index=index,
            key=spec.identity,
            started=start,
            finished=time.monotonic(),
            cpu_seconds=time.thread_time() - cpu,
            content=content,
            targets=len(item.task.query_indices),
        )
        return item.task

    def prepare(self) -> None:
        if self.mode == "resident" and not self.resident:
            self.resident = [self.generate(i, self.spec(i)) for i in range(self.pool_size)]

    def next_batch(self) -> tuple[Episode, ...]:
        if self.closed or self.pending:
            raise ValueError("source closed or awaiting acknowledgement")
        start = time.monotonic()
        self.prepare()
        if self.mode == "stream":
            while len(self.waiting) < self.prefetch * self.batch_size:
                index = self.submitted
                spec = self.spec(index)
                self.waiting.append((index, spec, self.pool.submit(self.generate, index, spec)))
                self.submitted += 1
                self.events.emit("queued", index=index, inflight=len(self.waiting))
            self.peak_inflight = max(self.peak_inflight, len(self.waiting))
        episodes: list[Episode] = []
        for offset in range(self.batch_size):
            if self.mode == "resident":
                index = (self.cursor + offset) % len(self.resident)
                spec, task = self.spec(index), self.resident[index]
            else:
                index, spec, future = self.waiting.popleft()
                if index != self.cursor + offset:
                    raise ValueError("out-of-order generation")
                task = future.result()
            episode = task.episode()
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

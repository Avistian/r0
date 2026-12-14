"""Bounded online generation with explicit consumption acknowledgements."""

import json
import multiprocessing
import os
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Self

import torch

from r0.modules.generation.lib.expected_plan import expected_plan_scope, independent_matching
from r0.modules.generation.lib.online_state import OnlineStreamState, online_request_id
from r0.modules.generation.lib.requests import RunRequest, generate_requested, record_matches
from r0.modules.generation.lib.source_acceptance import (
    bound_source_acceptance,
    selection_allows_training,
)
from r0.modules.priors import TrainingTask


@dataclass(frozen=True, slots=True)
class OnlineDatasetItem:
    task_id: int
    task: TrainingTask
    accepted_by_source: bool | None

    @property
    def training_eligible(self) -> bool:
        """Check before training; selection eligibility is not scientific usefulness."""
        return self.accepted_by_source is not False and selection_allows_training(
            json.loads(self.task.recipe_json)
        )


def _initialize_worker() -> None:
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    torch.set_num_threads(1)


def _produce(request: RunRequest, task_id: int) -> OnlineDatasetItem:
    with expected_plan_scope() as scope:
        task = generate_requested(request, task_id)
        record = json.loads(task.recipe_json)
        scope.matching = True
        if task.inputs.device.type != "cpu" or not record_matches(record, request, task_id):
            raise ValueError("online producer returned a different task or request")
    counts = bound_source_acceptance(record)
    accepted = (
        True if counts["accepted_by_source"] else False if counts["exhausted_by_source"] else None
    )
    return OnlineDatasetItem(task_id, task, accepted)


def generate_requested_task(request: RunRequest, task_id: int) -> OnlineDatasetItem:
    """Produce one validated CPU item without owning a background executor.

    Callers own scheduling and acknowledgement. This shares the online stream's
    identity and training-eligibility checks.
    """
    if request.device != "cpu" or not request.start <= task_id < request.start + request.count:
        raise ValueError("task must belong to the requested CPU interval")
    return _produce(request, task_id)


def task_matches_request(task: TrainingTask, request: RunRequest) -> bool:
    """Check retained task provenance against its requested identity and recipe."""
    record = json.loads(task.recipe_json)
    task_id = record.get("task_id")
    with independent_matching():
        return (
            type(task_id) is int
            and request.start <= task_id < request.start + request.count
            and record_matches(record, request, task_id)
        )


class OnlineDatasetStream:
    """Ordered per-rank CPU stream; prefetch never advances its checkpoint.

    Acknowledge each yielded item after consuming or explicitly skipping it.
    Save state with the trainer's model/optimizer checkpoint. State alone cannot
    prove that a model update was committed. The immutable request must also be
    saved and the generator/environment version pinned for numerical replay.
    """

    def __init__(
        self,
        request: RunRequest,
        *,
        workers: int = 1,
        rank: int = 0,
        world_size: int = 1,
        state: OnlineStreamState | None = None,
    ) -> None:
        if type(request) is not RunRequest:
            raise ValueError("online generation requires its exact run request")
        request.__post_init__()
        if request.device != "cpu":
            raise ValueError("online generation currently requires CPU")
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("online worker count must be 1..32")
        initial = OnlineStreamState(online_request_id(request), rank, world_size)
        if state is not None:
            if type(state) is not OnlineStreamState:
                raise ValueError("online resume requires its exact state record")
            state.__post_init__()
            if (state.request_id, state.rank, state.world_size, state.version) != (
                initial.request_id,
                initial.rank,
                initial.world_size,
                initial.version,
            ):
                raise ValueError("online state differs from request or rank partition")
            initial = state
        self._request = request
        self._workers = workers
        self._state = initial
        self._count = max(0, (request.count - 1 - rank) // world_size + 1)
        if initial.acknowledged > self._count:
            raise ValueError("online state consumed beyond its rank partition")
        self._next_submit = initial.acknowledged
        self._pool: ProcessPoolExecutor | None = None
        self._waiting: deque[tuple[int, Future[OnlineDatasetItem]]] = deque()
        self._current: OnlineDatasetItem | None = None
        self._failure: Exception | None = None
        self._closed = False

    @property
    def submitted(self) -> int:
        """Rank-local cursor including pending items. Only acknowledgements persist."""
        return self._next_submit

    @property
    def request(self) -> RunRequest:
        return self._request

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def current(self) -> OnlineDatasetItem | None:
        """The unacknowledged item remains available, including rejected evidence."""
        return self._current

    @property
    def failure(self) -> Exception | None:
        """Original producer error; its task identity remains next_task_id."""
        return self._failure

    @property
    def next_task_id(self) -> int | None:
        if self._state.acknowledged == self._count:
            return None
        return (
            self.request.start
            + self._state.rank
            + self._state.acknowledged * self._state.world_size
        )

    def state_dict(self) -> dict[str, Any]:
        return self._state.to_dict()

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("online stream is closed")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __iter__(self) -> Self:
        return self

    def _fill(self) -> None:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_worker,
            )
        while (
            len(self._waiting) + int(self._current is not None) < self.workers
            and self._next_submit < self._count
        ):
            task_id = (
                self.request.start + self._state.rank + self._next_submit * self._state.world_size
            )
            future = self._pool.submit(_produce, self.request, task_id)
            self._waiting.append((task_id, future))
            self._next_submit += 1

    def __next__(self) -> OnlineDatasetItem:
        if self._closed:
            raise RuntimeError("online stream is closed")
        if self._current is not None:
            raise RuntimeError("acknowledge the current dataset before requesting another")
        if self.next_task_id is None:
            raise StopIteration
        if self._failure is not None:
            raise self._failure
        self._fill()
        _, future = self._waiting[0]
        try:
            self._current = future.result()
        except Exception as error:
            self._failure = error
            raise
        self._waiting.popleft()
        return self._current

    def acknowledge(self, task_id: int, *, used_for_training: bool = True) -> None:
        if self._closed:
            raise RuntimeError("online stream is closed")
        item = self._current
        if (
            type(task_id) is not int
            or type(used_for_training) is not bool
            or item is None
            or task_id != item.task_id
        ):
            raise ValueError("acknowledgement must identify the current online dataset")
        if used_for_training and item.accepted_by_source is False:
            raise ValueError("an exhausted source candidate cannot be acknowledged as trained")
        if used_for_training and not item.training_eligible:
            raise ValueError("query-dependent source selection cannot be acknowledged as trained")
        self._state = replace(
            self._state,
            acknowledged=self._state.acknowledged + 1,
            trained=self._state.trained + int(used_for_training),
            accepted_by_source=self._state.accepted_by_source
            + int(item.accepted_by_source is True),
            exhausted_by_source=self._state.exhausted_by_source
            + int(item.accepted_by_source is False),
            source_acceptance_unassessed=(
                self._state.source_acceptance_unassessed + int(item.accepted_by_source is None)
            ),
        )
        self._current = None
        # Replenish only when the consumer has acknowledged, not when it yielded.
        self._fill()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _, future in self._waiting:
            future.cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._waiting.clear()

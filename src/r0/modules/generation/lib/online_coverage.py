"""Interleave exact authored coverage quotas while generating on demand."""

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Self

from r0.modules.generation.lib.coverage import CoveragePlan, coverage_allocations
from r0.modules.generation.lib.online_coverage_schedule import CoverageSchedule, CoverageTicket
from r0.modules.generation.lib.online_coverage_state import (
    OnlineCoverageState,
    OnlineCoverageStratumState,
    validate_coverage_prefix,
)
from r0.modules.generation.lib.requests import RunRequest, generate_requested, record_matches
from r0.modules.generation.lib.source_acceptance import (
    bound_source_acceptance,
    selection_allows_training,
)
from r0.modules.priors import TrainingTask


@dataclass(frozen=True, slots=True)
class OnlineCoverageItem:
    position: int
    stratum: str
    task_id: int
    task: TrainingTask
    accepted_by_source: bool | None

    @property
    def training_eligible(self) -> bool:
        """Check before training; selection eligibility is not scientific usefulness."""
        return self.accepted_by_source is not False and selection_allows_training(
            json.loads(self.task.recipe_json)
        )


def _produce_coverage(template: RunRequest, ticket: CoverageTicket) -> OnlineCoverageItem:
    request = replace(template, start=ticket.task_id, count=1)
    task = generate_requested(request, ticket.task_id)
    record = json.loads(task.recipe_json)
    if task.inputs.device.type != "cpu" or not record_matches(record, request, ticket.task_id):
        raise ValueError("online coverage producer returned a different task or request")
    counts = bound_source_acceptance(record)
    accepted = (
        True if counts["accepted_by_source"] else False if counts["exhausted_by_source"] else None
    )
    return OnlineCoverageItem(ticket.position, ticket.stratum, ticket.task_id, task, accepted)


class OnlineCoverageStream:
    """Exact finite candidate quotas, deterministically interleaved across strata.

    Midpoint ordering is an r0 operational schedule, not iid sampling or a paper's
    undisclosed mixture law. Only acknowledged items advance checkpoint state.
    Other ranks' schedule positions are skipped without constructing their tables.
    """

    def __init__(
        self,
        plan: CoveragePlan,
        *,
        workers: int = 1,
        rank: int = 0,
        world_size: int = 1,
        state: OnlineCoverageState | None = None,
    ) -> None:
        if type(plan) is not CoveragePlan:
            raise ValueError("online coverage requires its exact plan")
        plan.__post_init__()
        if any(stratum.request.device != "cpu" for stratum in plan.strata):
            raise ValueError("online coverage currently requires CPU")
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("online coverage worker count must be 1..32")
        allocations = coverage_allocations(plan)
        initial = OnlineCoverageState(
            plan.identity,
            tuple(OnlineCoverageStratumState(a.key) for a in allocations),
            rank,
            world_size,
        )
        if state is not None:
            if type(state) is not OnlineCoverageState:
                raise ValueError("online coverage resume requires its exact state")
            if (state.rank, state.world_size) != (rank, world_size):
                raise ValueError("online coverage checkpoint rank partition differs")
            initial = state
        validate_coverage_prefix(initial, plan, allocations)
        self._plan = plan
        self._workers = workers
        self._state = initial
        self._schedule = CoverageSchedule(allocations, initial)
        self._templates = {s.key: s.request for s in plan.strata}
        self._pool: ThreadPoolExecutor | None = None
        self._waiting: deque[tuple[CoverageTicket, Future[OnlineCoverageItem]]] = deque()
        self._current: OnlineCoverageItem | None = None
        self._current_ticket: CoverageTicket | None = None
        self._failure: Exception | None = None
        self._failure_task_id: int | None = None
        self._closed = False

    @property
    def plan(self) -> CoveragePlan:
        return self._plan

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def current(self) -> OnlineCoverageItem | None:
        return self._current

    @property
    def failure(self) -> Exception | None:
        return self._failure

    @property
    def failure_task_id(self) -> int | None:
        return self._failure_task_id

    @property
    def next_position(self) -> int | None:
        position = self._state.rank + self._state.acknowledged * self._state.world_size
        return position if position < self.plan.total else None

    def state_dict(self) -> dict[str, Any]:
        return self._state.to_dict()

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("online coverage stream is closed")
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
            self._pool = ThreadPoolExecutor(max_workers=self.workers)
        while len(self._waiting) + int(self._current is not None) < self.workers:
            ticket = self._schedule.next_for_rank(self._state.rank, self._state.world_size)
            if ticket is None:
                return
            future = self._pool.submit(_produce_coverage, self._templates[ticket.stratum], ticket)
            self._waiting.append((ticket, future))

    def __next__(self) -> OnlineCoverageItem:
        if self._closed:
            raise RuntimeError("online coverage stream is closed")
        if self._current is not None:
            raise RuntimeError("acknowledge the current coverage dataset before requesting another")
        if self.next_position is None:
            raise StopIteration
        if self._failure is not None:
            raise self._failure
        self._fill()
        ticket, future = self._waiting[0]
        try:
            self._current = future.result()
        except Exception as error:
            self._failure = error
            self._failure_task_id = ticket.task_id
            raise
        self._current_ticket = ticket
        self._waiting.popleft()
        return self._current

    def acknowledge(self, task_id: int, *, used_for_training: bool = True) -> None:
        if self._closed:
            raise RuntimeError("online coverage stream is closed")
        item, ticket = self._current, self._current_ticket
        if (
            type(task_id) is not int
            or type(used_for_training) is not bool
            or item is None
            or ticket is None
            or task_id != item.task_id
        ):
            raise ValueError("acknowledgement must identify the current coverage dataset")
        if used_for_training and item.accepted_by_source is False:
            raise ValueError("an exhausted source candidate cannot be acknowledged as trained")
        if used_for_training and not item.training_eligible:
            raise ValueError("query-dependent source selection cannot be acknowledged as trained")
        states: list[OnlineCoverageStratumState] = []
        for saved, scheduled in zip(self._state.strata, ticket.prefix, strict=True):
            changed = replace(saved, scheduled=scheduled)
            if saved.key == item.stratum:
                changed = replace(
                    changed,
                    acknowledged=changed.acknowledged + 1,
                    trained=changed.trained + int(used_for_training),
                    accepted_by_source=changed.accepted_by_source
                    + int(item.accepted_by_source is True),
                    exhausted_by_source=changed.exhausted_by_source
                    + int(item.accepted_by_source is False),
                    source_acceptance_unassessed=(
                        changed.source_acceptance_unassessed + int(item.accepted_by_source is None)
                    ),
                )
            states.append(changed)
        self._state = replace(
            self._state,
            strata=tuple(states),
            acknowledged=self._state.acknowledged + 1,
        )
        self._current = self._current_ticket = None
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

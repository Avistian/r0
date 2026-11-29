"""Exact finite allocation ordering without a task-sized permutation or ID list."""

import heapq
from dataclasses import dataclass
from fractions import Fraction

from r0.modules.generation.lib.coverage import CoverageAllocation
from r0.modules.generation.lib.online_coverage_state import OnlineCoverageState, priority


@dataclass(frozen=True, slots=True)
class CoverageTicket:
    position: int
    stratum: str
    task_id: int
    prefix: tuple[int, ...]


class CoverageSchedule:
    """Scheduling is speculative; only a ticket's acknowledgement commits it."""

    def __init__(
        self, allocations: tuple[CoverageAllocation, ...], state: OnlineCoverageState
    ) -> None:
        self.allocations = allocations
        self.counts = [s.scheduled for s in state.strata]
        self.position = sum(self.counts)
        self._indices = {a.key: index for index, a in enumerate(allocations)}
        self._heap: list[tuple[Fraction, str]] = [
            priority(count, allocation.count, allocation.key)
            for count, allocation in zip(self.counts, allocations, strict=True)
            if count < allocation.count
        ]
        heapq.heapify(self._heap)

    def next_for_rank(self, rank: int, world_size: int) -> CoverageTicket | None:
        while self._heap:
            _, key = heapq.heappop(self._heap)
            index = self._indices[key]
            allocation = self.allocations[index]
            local_index = self.counts[index]
            position = self.position
            self.position += 1
            self.counts[index] += 1
            if self.counts[index] < allocation.count:
                heapq.heappush(self._heap, priority(self.counts[index], allocation.count, key))
            if position % world_size == rank:
                return CoverageTicket(
                    position, key, allocation.start + local_index, tuple(self.counts)
                )
        return None

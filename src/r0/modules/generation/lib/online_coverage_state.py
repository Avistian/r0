"""Bounded acknowledged-prefix state for exact-quota online coverage."""

from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from typing import Any

from r0.modules.generation.lib.coverage import CoverageAllocation, CoveragePlan


@dataclass(frozen=True, slots=True)
class OnlineCoverageStratumState:
    key: str
    scheduled: int = 0
    acknowledged: int = 0
    trained: int = 0
    accepted_by_source: int = 0
    exhausted_by_source: int = 0
    source_acceptance_unassessed: int = 0

    def __post_init__(self) -> None:
        if (
            type(self.key) is not str
            or not self.key
            or len(self.key) > 96
            or any(
                type(value) is not int or not 0 <= value <= 100_000_000
                for value in (
                    self.scheduled,
                    self.acknowledged,
                    self.trained,
                    self.accepted_by_source,
                    self.exhausted_by_source,
                    self.source_acceptance_unassessed,
                )
            )
            or self.acknowledged > self.scheduled
            or self.acknowledged
            != (
                self.accepted_by_source
                + self.exhausted_by_source
                + self.source_acceptance_unassessed
            )
            or self.trained > self.acknowledged - self.exhausted_by_source
        ):
            raise ValueError("invalid online coverage stratum state")


@dataclass(frozen=True, slots=True)
class OnlineCoverageState:
    plan_id: str
    strata: tuple[OnlineCoverageStratumState, ...]
    rank: int = 0
    world_size: int = 1
    acknowledged: int = 0
    version: str = "online-coverage-midpoint-merge-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "online-coverage-midpoint-merge-v1"
            or type(self.plan_id) is not str
            or len(self.plan_id) != 64
            or any(c not in "0123456789abcdef" for c in self.plan_id)
            or type(self.rank) is not int
            or type(self.world_size) is not int
            or not 0 <= self.rank < self.world_size <= 2**31
            or type(self.acknowledged) is not int
            or not 0 <= self.acknowledged <= 100_000_000
            or type(self.strata) is not tuple
            or not 1 <= len(self.strata) <= 4096
            or any(type(s) is not OnlineCoverageStratumState for s in self.strata)
        ):
            raise ValueError("invalid online coverage state")
        for stratum in self.strata:
            stratum.__post_init__()
        keys = tuple(s.key for s in self.strata)
        if keys != tuple(sorted(set(keys))):
            raise ValueError("online coverage state requires canonical unique stratum keys")
        prefix = (
            self.rank + (self.acknowledged - 1) * self.world_size + 1 if self.acknowledged else 0
        )
        if (
            sum(s.acknowledged for s in self.strata) != self.acknowledged
            or sum(s.scheduled for s in self.strata) != prefix
        ):
            raise ValueError("online coverage consumed counts disagree with scheduled prefix")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnlineCoverageState":
        if type(data) is not dict or set(data) != {field.name for field in fields(cls)}:
            raise ValueError("online coverage state requires complete known fields")
        raw = data["strata"]
        if type(raw) not in (list, tuple) or not 1 <= len(raw) <= 4096:
            raise ValueError("online coverage strata must be bounded records")
        expected = {field.name for field in fields(OnlineCoverageStratumState)}
        if any(type(item) is not dict or set(item) != expected for item in raw):
            raise ValueError("online coverage stratum requires complete known fields")
        values = dict(data)
        values["strata"] = tuple(OnlineCoverageStratumState(**item) for item in raw)
        return cls(**values)


def priority(local_index: int, count: int, key: str) -> tuple[Fraction, str]:
    """Exact midpoint spacing, with canonical key ordering for equal fractions."""
    return Fraction(2 * local_index + 1, 2 * count), key


def validate_coverage_prefix(
    state: OnlineCoverageState,
    plan: CoveragePlan,
    allocations: tuple[CoverageAllocation, ...],
) -> None:
    state.__post_init__()
    if state.plan_id != plan.identity or tuple(s.key for s in state.strata) != tuple(
        a.key for a in allocations
    ):
        raise ValueError("online coverage state belongs to a different plan")
    count = max(0, (plan.total - 1 - state.rank) // state.world_size + 1)
    if state.acknowledged > count:
        raise ValueError("online coverage consumed beyond rank partition")
    previous: list[tuple[Fraction, str]] = []
    following: list[tuple[Fraction, str]] = []
    prefix = sum(s.scheduled for s in state.strata)
    for saved, allocation in zip(state.strata, allocations, strict=True):
        if saved.scheduled > allocation.count:
            raise ValueError("online coverage scheduled count exceeds stratum quota")
        # An own-rank count cannot exceed either the stratum prefix or all rank
        # positions, and must leave enough other positions for other strata.
        if (
            not max(0, state.acknowledged - (prefix - saved.scheduled))
            <= saved.acknowledged
            <= min(state.acknowledged, saved.scheduled)
        ):
            raise ValueError("online coverage own-rank count exceeds prefix bounds")
        if saved.scheduled:
            previous.append(priority(saved.scheduled - 1, allocation.count, allocation.key))
        if saved.scheduled < allocation.count:
            following.append(priority(saved.scheduled, allocation.count, allocation.key))
    if previous and following and max(previous) >= min(following):
        raise ValueError("online coverage checkpoint is not a canonical scheduled prefix")

"""Predetermined phase quotas with lazy global identities, separate from consumption."""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, cast

from r0.modules.generation.lib.coverage import (
    CoveragePlan,
    coverage_allocations,
    coverage_plan_from_json,
    coverage_shard,
    planned_coverage,
)
from r0.modules.generation.lib.requests import RunRequest

_LIMIT = 16 * 1024 * 1024
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\Z")


@dataclass(frozen=True, slots=True)
class CurriculumPhase:
    key: str
    plan: CoveragePlan

    def __post_init__(self) -> None:
        if (
            type(self.key) is not str
            or not _NAME.fullmatch(self.key)
            or type(self.plan) is not CoveragePlan
        ):
            raise ValueError("curriculum phase requires a bounded name and coverage plan")
        if self.plan.start != 0:
            raise ValueError("curriculum phase templates must start at zero")


@dataclass(frozen=True, slots=True)
class CurriculumPlan:
    phases: tuple[CurriculumPhase, ...]
    start: int = 0
    version: str = "generation-curriculum-v1"

    def __post_init__(self) -> None:
        if (
            type(self.phases) is not tuple
            or not 1 <= len(self.phases) <= 128
            or any(type(p) is not CurriculumPhase for p in self.phases)
        ):
            raise ValueError("curriculum requires 1..128 explicit phases")
        if len({p.key for p in self.phases}) != len(self.phases):
            raise ValueError("curriculum phase names must be unique")
        total = sum(p.plan.total for p in self.phases)
        if total > 100_000_000:
            raise ValueError("curriculum exceeds 100 million proposed source tasks")
        if type(self.start) is not int or not 0 <= self.start < self.start + total <= 2**63:
            raise ValueError("invalid curriculum start identity")
        if self.version != "generation-curriculum-v1":
            raise ValueError("unknown curriculum version")
        # Bound nested documents before building the combined canonical document.
        if (
            sum(len(p.plan.to_json().encode()) + len(p.key) + 32 for p in self.phases) + 256
            > _LIMIT
        ):
            raise ValueError("curriculum document exceeds 16 MiB")

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "start": self.start,
                "phases": [
                    {"key": p.key, "plan": json.loads(p.plan.to_json())} for p in self.phases
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def curriculum_plan_from_json(document: str) -> CurriculumPlan:
    if type(document) is not str or len(document.encode()) > _LIMIT:
        raise ValueError("curriculum requires bounded JSON")
    raw = json.loads(document)
    if type(raw) is not dict or set(cast(dict[str, Any], raw)) != {"version", "start", "phases"}:
        raise ValueError("curriculum document fields differ")
    raw = cast(dict[str, Any], raw)
    phases = raw["phases"]
    if type(phases) is not list or not 1 <= len(cast(list[Any], phases)) <= 128:
        raise ValueError("curriculum requires 1..128 phases")
    result: list[CurriculumPhase] = []
    for phase in cast(list[Any], phases):
        if type(phase) is not dict or set(cast(dict[str, Any], phase)) != {"key", "plan"}:
            raise ValueError("curriculum phase fields differ")
        phase = cast(dict[str, Any], phase)
        result.append(
            CurriculumPhase(phase["key"], coverage_plan_from_json(json.dumps(phase["plan"])))
        )
    return CurriculumPlan(tuple(result), raw["start"], raw["version"])


def curriculum_phase_plan(plan: CurriculumPlan, index: int) -> CoveragePlan:
    if (
        type(plan) is not CurriculumPlan
        or type(index) is not int
        or not 0 <= index < len(plan.phases)
    ):
        raise ValueError("curriculum phase index lies outside plan")
    start = plan.start + sum(p.plan.total for p in plan.phases[:index])
    return replace(plan.phases[index].plan, start=start)


@dataclass(frozen=True, slots=True)
class CurriculumShard:
    curriculum_id: str
    index: int
    phase_index: int
    phase_key: str
    local_index: int
    stratum: str
    request: RunRequest


def curriculum_shard(plan: CurriculumPlan, index: int) -> CurriculumShard:
    if type(plan) is not CurriculumPlan or type(index) is not int or index < 0:
        raise ValueError("curriculum shard index must be a nonnegative integer")
    first = 0
    for phase_index, phase in enumerate(plan.phases):
        count = sum(a.shards for a in coverage_allocations(phase.plan))
        if index < first + count:
            shard = coverage_shard(curriculum_phase_plan(plan, phase_index), index - first)
            return CurriculumShard(
                plan.identity,
                index,
                phase_index,
                phase.key,
                index - first,
                shard.stratum,
                shard.request,
            )
        first += count
    raise ValueError("curriculum shard index lies outside plan")


def planned_curriculum(plan: CurriculumPlan) -> dict[str, Any]:
    phases: list[dict[str, Any]] = []
    first = 0
    for index, phase in enumerate(plan.phases):
        concrete = curriculum_phase_plan(plan, index)
        coverage = planned_coverage(concrete)
        phases.append(
            {"key": phase.key, "start": concrete.start, "first_shard": first, "coverage": coverage}
        )
        first += coverage["shards"]
    return {
        "curriculum_id": plan.identity,
        "version": plan.version,
        "total": sum(p.plan.total for p in plan.phases),
        "shards": first,
        "phases": phases,
        "status": "PLANNED_NOT_GENERATED",
        "policy": "predetermined phase quotas",
        "ordering": "phase order then canonical stratum blocks; no random selection probability",
        "training_consumption": "NOT_MEASURED",
    }

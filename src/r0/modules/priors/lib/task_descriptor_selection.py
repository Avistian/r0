"""Bounded, explicitly authored multi-objective task selection; no inferred paper laws."""

import math
from dataclasses import dataclass

_OBJECTIVES = (
    "subgraph-edge-density",
    "normalized-longest-path",
    "mean-absolute-feature-correlation",
    "constant-feature-fraction",
)


@dataclass(frozen=True, slots=True)
class TaskDescriptorPlan:
    count: int
    objectives: tuple[str, ...]
    directions: tuple[str, ...]
    weights: tuple[float, ...]
    scales: tuple[float, ...]
    calibration_rows: int
    ties: str = "lowest-candidate-index"
    version: str = "task-descriptor-selection-r0-v1"

    def __post_init__(self) -> None:
        width = len(self.objectives)
        if (
            self.version != "task-descriptor-selection-r0-v1"
            or self.ties != "lowest-candidate-index"
            or type(self.count) is not int
            or not 1 <= self.count <= 64
            or type(self.calibration_rows) is not int
            or not 2 <= self.calibration_rows <= 1024
            or any(
                type(v) is not tuple
                for v in (self.objectives, self.directions, self.weights, self.scales)
            )
            or not 2 <= width <= 4
            or len(set(self.objectives)) != width
            or any(v not in _OBJECTIVES for v in self.objectives)
            or len(self.directions) != width
            or any(v not in ("minimize", "maximize") for v in self.directions)
            or len(self.weights) != width
            or len(self.scales) != width
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in (*self.weights, *self.scales)
            )
        ):
            raise ValueError(
                "task descriptor selection needs explicit bounded objectives and scales"
            )


@dataclass(frozen=True, slots=True)
class TaskDescriptor:
    identity: str
    values: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if (
            type(self.identity) is not str
            or len(self.identity) != 64
            or any(c not in "0123456789abcdef" for c in self.identity)
            or type(self.values) is not tuple
            or len(self.values) != 4
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                for v in self.values
            )
        ):
            raise ValueError("task descriptors require identity and four unit-interval attributes")


def _rank(
    descriptors: tuple[TaskDescriptor, ...], plan: TaskDescriptorPlan
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[int, ...]]:
    positions = tuple(_OBJECTIVES.index(name) for name in plan.objectives)
    directed = tuple(
        tuple(
            d.values[j] * (1 if direction == "maximize" else -1)
            for j, direction in zip(positions, plan.directions, strict=True)
        )
        for d in descriptors
    )
    scores = tuple(
        math.fsum(
            v / scale * weight
            for v, scale, weight in zip(row, plan.scales, plan.weights, strict=True)
        )
        for row in directed
    )
    if any(not math.isfinite(v) for v in scores):
        raise ValueError("nonfinite descriptor score; no clipping or retry")
    pending = set(range(len(descriptors)))
    ranks = [-1] * len(descriptors)
    rank = 0
    while pending:
        front = [
            i
            for i in sorted(pending)
            if not any(
                all(a >= b for a, b in zip(directed[j], directed[i], strict=True))
                and any(a > b for a, b in zip(directed[j], directed[i], strict=True))
                for j in pending
                if j != i
            )
        ]
        for i in front:
            ranks[i] = rank
        pending.difference_update(front)
        rank += 1
    order = tuple(sorted(range(len(descriptors)), key=lambda i: (ranks[i], -scores[i], i)))
    return tuple(ranks), scores, order


@dataclass(frozen=True, slots=True)
class TaskDescriptorSelection:
    descriptors: tuple[TaskDescriptor, ...]
    plan: TaskDescriptorPlan
    pareto_ranks: tuple[int, ...]
    weighted_scores: tuple[float, ...]
    ordered_indices: tuple[int, ...]
    indices: tuple[int, ...]
    version: str = "task-descriptor-selection-receipt-r0-v1"

    def __post_init__(self) -> None:
        _admit(self.descriptors, self.plan)
        expected = _rank(self.descriptors, self.plan)
        if (
            self.version != "task-descriptor-selection-receipt-r0-v1"
            or (self.pareto_ranks, self.weighted_scores, self.ordered_indices) != expected
            or self.indices != self.ordered_indices[: self.plan.count]
            or any(
                type(v) is not tuple
                for v in (
                    self.pareto_ranks,
                    self.weighted_scores,
                    self.ordered_indices,
                    self.indices,
                )
            )
            or any(
                type(v) is not int
                for v in (*self.pareto_ranks, *self.ordered_indices, *self.indices)
            )
            or any(type(v) is not float for v in self.weighted_scores)
        ):
            raise ValueError("descriptor selection receipt differs from explicit ranking")


def _admit(descriptors: tuple[TaskDescriptor, ...], plan: TaskDescriptorPlan) -> None:
    if (
        type(plan) is not TaskDescriptorPlan
        or type(descriptors) is not tuple
        or not plan.count <= len(descriptors) <= 64
        or any(type(d) is not TaskDescriptor for d in descriptors)
    ):
        raise ValueError("descriptor candidates exceed admitted identities or count")


def select_task_descriptors(
    descriptors: tuple[TaskDescriptor, ...], plan: TaskDescriptorPlan
) -> TaskDescriptorSelection:
    """Pareto layers first, explicit weighted score within each layer, stable index ties.

    All candidate descriptors and dominated layers are retained; selecting fewer
    candidates is an explicit caller choice, not a generator rejection/redraw.
    """
    _admit(descriptors, plan)
    ranks, scores, order = _rank(descriptors, plan)
    return TaskDescriptorSelection(descriptors, plan, ranks, scores, order, order[: plan.count])

"""Explicit categorical subgroup observations and separately retained target effects."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import (
    GenerationResourceError,
    NumericalGenerationError,
)
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.training_features import TrainingFeature

_DEFAULT = CausalLimits()


@dataclass(frozen=True, slots=True)
class SubgroupObservationPlan:
    column: int
    weights: tuple[int, ...]
    intercepts: tuple[float, ...] = ()
    interaction_columns: tuple[int, ...] = ()
    interaction_weights: tuple[tuple[float, ...], ...] = ()
    projection_scale: float = 0.0
    shock_scales: tuple[float, ...] = ()
    vocabulary: tuple[str, ...] = ()
    version: str = "r0-subgroup-observation-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-subgroup-observation-v1"
            or type(self.column) is not int
            or not 0 <= self.column < 256
            or type(self.weights) is not tuple
            or not 1 <= len(self.weights) <= 64
            or any(type(w) is not int or not 0 <= w <= 1_000_000_000 for w in self.weights)
            or not sum(self.weights)
            or type(self.intercepts) is not tuple
            or self.intercepts
            and len(self.intercepts) != len(self.weights)
            or any(not finite_number(v) for v in self.intercepts)
            or type(self.shock_scales) is not tuple
            or self.shock_scales
            and len(self.shock_scales) != len(self.weights)
            or any(not finite_number(v) or v < 0 for v in self.shock_scales)
            or not finite_number(self.projection_scale)
            or self.projection_scale < 0
            or type(self.interaction_columns) is not tuple
            or len(self.interaction_columns) > 255
            or any(type(c) is not int or not 0 <= c < 256 for c in self.interaction_columns)
            or len(set(self.interaction_columns)) != len(self.interaction_columns)
            or self.column in self.interaction_columns
            or type(self.interaction_weights) is not tuple
            or bool(self.interaction_columns) != bool(self.interaction_weights)
            or self.interaction_weights
            and len(self.interaction_weights) != len(self.weights)
            or any(
                type(row) is not tuple
                or len(row) != len(self.interaction_columns)
                or any(not finite_number(value) for value in row)
                for row in self.interaction_weights
            )
            or type(self.vocabulary) is not tuple
            or self.vocabulary
            and len(self.vocabulary) != len(self.weights)
        ):
            raise ValueError("invalid explicit subgroup observation plan")
        TrainingFeature("categorical", self.labels)

    @property
    def labels(self) -> tuple[str, ...]:
        return self.vocabulary or tuple(f"group-{i}" for i in range(len(self.weights)))


def subgroup_observation_from_dict(data: Any) -> SubgroupObservationPlan:
    if type(data) is not dict:
        raise ValueError("subgroup plan requires an object")
    values = dict(cast(dict[str, Any], data))
    for key in ("weights", "intercepts", "interaction_columns", "shock_scales", "vocabulary"):
        if key in values:
            if type(values[key]) not in (tuple, list) or len(values[key]) > 256:
                raise ValueError("subgroup controls require bounded arrays")
            values[key] = tuple(values[key])
    raw = values.get("interaction_weights", ())
    if type(raw) not in (tuple, list) or len(raw) > 64:
        raise ValueError("subgroup interaction rows exceed bounds")
    if any(type(row) not in (tuple, list) or len(row) > 256 for row in raw):
        raise ValueError("subgroup interaction columns exceed bounds")
    values["interaction_weights"] = tuple(tuple(row) for row in raw)
    return SubgroupObservationPlan(**values)


def apply_subgroup_observation(
    plan: SubgroupObservationPlan,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    rng: np.random.Generator,
    task_type: str,
    schema: tuple[TrainingFeature, ...] = (),
    limits: CausalLimits = _DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, tuple[TrainingFeature, ...], dict[str, Any]]:
    if (
        type(plan) is not SubgroupObservationPlan
        or type(limits) is not CausalLimits
        or type(rng) is not np.random.Generator
        or task_type != "regression"
        or type(inputs) is not torch.Tensor
        or inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 2 <= inputs.shape[0] <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or type(targets) is not torch.Tensor
        or targets.device.type != "cpu"
        or targets.dtype != torch.float64
        or targets.shape != (len(inputs),)
        or type(schema) is not tuple
        or any(type(f) is not TrainingFeature for f in schema)
        or schema
        and len(schema) != inputs.shape[1]
        or any(
            c >= inputs.shape[1] or schema and schema[c].kind != "continuous"
            for c in (plan.column, *plan.interaction_columns)
        )
    ):
        raise ValueError("subgroups require complete CPU float64 regression and continuous columns")
    rows, groups = len(inputs), len(plan.weights)
    if (
        4 * rows + groups * (4 + len(plan.interaction_columns)) > limits.parameters
        or 131072 + 256 * inputs.numel() + 512 * rows > limits.working_bytes
    ):
        raise GenerationResourceError("subgroup observation workspace exceeds limits")
    if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise ValueError("subgroups require finite original values before masking")
    x, y = inputs.detach().numpy().copy(), targets.detach().numpy().copy()
    binding = hashlib.sha256(
        encode((asdict(plan), [asdict(f) for f in schema], tuple(x.shape))).encode()
    )
    binding.update(x.astype("<f8").tobytes())
    binding.update(y.astype("<f8").tobytes())
    with raw_transactions({"subgroup": rng}, None) as (streams, _):
        active = streams["subgroup"]
        initial = snapshot_generator(active)
        tickets = active.integers(sum(plan.weights), size=rows)
        membership = np.searchsorted(np.cumsum(plan.weights), tickets, side="right")
        projection = active.normal(size=groups) if plan.projection_scale else np.zeros(groups)
        shocks = active.normal(size=rows) if any(plan.shock_scales) else np.zeros(rows)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.asarray(plan.intercepts or (0.0,) * groups)[membership].copy()
            delta += plan.projection_scale * projection[membership]
            if plan.interaction_columns:
                delta += np.sum(
                    np.asarray(plan.interaction_weights)[membership]
                    * x[:, plan.interaction_columns],
                    axis=1,
                )
            delta += np.asarray(plan.shock_scales or (0.0,) * groups)[membership] * shocks
            y += delta
        if not np.isfinite(delta).all() or not np.isfinite(y).all():
            raise NumericalGenerationError("nonfinite subgroup output; no clipping or retry")
        x[:, plan.column] = membership
        output_schema = list(schema or (TrainingFeature(),) * x.shape[1])
        output_schema[plan.column] = TrainingFeature("categorical", plan.labels)
        return (
            torch.tensor(x),
            torch.tensor(y),
            tuple(output_schema),
            {
                "plan": asdict(plan),
                "binding": binding.hexdigest(),
                "tickets": tickets.tolist(),
                "groups": membership.tolist(),
                "counts": np.bincount(membership, minlength=groups).tolist(),
                "raw_projection": projection.tolist(),
                "raw_shocks": shocks.tolist(),
                "target_delta": delta.tolist(),
                "initial": asdict(initial),
                "final": asdict(snapshot_generator(active)),
            },
        )

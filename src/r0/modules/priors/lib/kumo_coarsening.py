"""Source-rate coarsening with explicit authored calibration and sampling laws."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class KumoCoarseningPlan:
    stage: int
    fraction_bounds: tuple[float, float]
    levels: tuple[int, ...]
    equal_frequency_probability: float
    fit_scope: str
    rounding: str
    version: str = "kumo-coarsening-authored-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "kumo-coarsening-authored-v1"
            or type(self.stage) is not int
            or self.stage not in (1, 2, 3)
            or type(self.fraction_bounds) is not tuple
            or len(self.fraction_bounds) != 2
            or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in self.fraction_bounds
            )
            or not 0 < self.fraction_bounds[0] <= self.fraction_bounds[1] <= 1
            or type(self.levels) is not tuple
            or not 1 <= len(self.levels) <= 7
            or len(set(self.levels)) != len(self.levels)
            or any(type(v) is not int or not 2 <= v <= 8 for v in self.levels)
            or type(self.equal_frequency_probability) not in (int, float)
            or not 0 <= self.equal_frequency_probability <= 1
            or self.fit_scope not in ("context", "population")
            or self.rounding != "support-span-nearest-even-clipped"
        ):
            raise ValueError("coarsening requires explicit bounded authored laws")


def kumo_coarsening_from_dict(data: dict[str, Any]) -> KumoCoarseningPlan:
    values = gp_fields(data, KumoCoarseningPlan)
    for key in ("fraction_bounds", "levels"):
        if type(values[key]) not in (tuple, list):
            raise ValueError("coarsening choices require sequences")
        values[key] = tuple(values[key])
    return KumoCoarseningPlan(**values)


def apply_kumo_coarsening(
    plan: KumoCoarseningPlan,
    inputs: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...],
    *,
    rng: np.random.Generator,
    limits: CausalLimits,
) -> tuple[torch.Tensor, dict[str, Any]]:
    plan.__post_init__()
    if (
        inputs.dtype != torch.float64
        or inputs.device.type != "cpu"
        or inputs.ndim != 2
        or not 2 <= len(inputs) <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or schema
        and len(schema) != inputs.shape[1]
        or 16 * inputs.numel() > limits.parameters
        or 512 * inputs.numel() > limits.working_bytes
    ):
        raise ValueError("coarsening input exceeds bounded CPU geometry")
    if not torch.isfinite(inputs).all():
        raise ValueError("coarsening requires complete finite inputs")
    if (
        context_indices.dtype != torch.int64
        or context_indices.device.type != "cpu"
        or context_indices.ndim != 1
        or not 1 <= len(context_indices) <= len(inputs)
        or len(np.unique(context_indices.numpy())) != len(context_indices)
        or torch.any(context_indices < 0)
        or torch.any(context_indices >= len(inputs))
    ):
        raise ValueError("coarsening requires unique in-range context rows")
    eligible = [i for i in range(inputs.shape[1]) if not schema or schema[i].kind == "continuous"]
    receipt: dict[str, Any] = dict(
        version=plan.version,
        applied=False,
        source_table_probability=0.1,
        fit_scope=plan.fit_scope,
        eligible_columns=eligible,
        columns=[],
        source_unspecified="share/level/mode laws, fit scope, rounding and ties are authored",
    )
    if plan.stage == 1:
        return inputs.clone(), {**receipt, "status": "stage-disabled", "table_draw": None}
    draw = float(rng.random())
    receipt["table_draw"] = draw
    if draw >= 0.1 or not eligible:
        return inputs.clone(), {
            **receipt,
            "status": "gate-off" if draw >= 0.1 else "no-continuous-columns",
        }
    fraction = float(rng.uniform(*plan.fraction_bounds))
    count = math.ceil(fraction * len(eligible))
    selected = tuple(int(c) for c in rng.choice(eligible, count, replace=False))
    fit_rows = context_indices.numpy() if plan.fit_scope == "context" else np.arange(len(inputs))
    values = inputs.numpy()
    output = values.copy()
    fitted: list[dict[str, Any]] = []
    for column in selected:
        levels = int(rng.choice(plan.levels))
        equal_frequency = float(rng.random()) < plan.equal_frequency_probability
        support = values[fit_rows, column]
        if equal_frequency:
            magnitude = max(float(np.max(np.abs(support))), 1.0)
            edges = (
                np.quantile(support / magnitude, np.arange(1, levels) / levels, method="linear")
                * magnitude
            )
            output[:, column] = np.searchsorted(edges, values[:, column], side="right")
            detail = dict(method="equal-frequency", edges=edges.tolist(), tie_rule="right")
        else:
            low, high = float(support.min()), float(support.max())
            # Scale before subtraction to avoid overflow on finite extreme columns.
            magnitude = max(abs(low), abs(high), 1.0)
            lower, upper = low / magnitude, high / magnitude
            span = upper - lower
            if span == 0:
                output[:, column] = low
            else:
                position = np.clip(values[:, column] / magnitude, lower, upper)
                codes = np.rint((position - lower) / span * (levels - 1))
                output[:, column] = (lower + codes / (levels - 1) * span) * magnitude
            detail = dict(
                method="fixed-step", lower=low, upper=high, levels=levels, rounding=plan.rounding
            )
        fitted.append(
            dict(
                column=column,
                requested_levels=levels,
                observed_levels=int(len(np.unique(output[:, column]))),
                **detail,
            )
        )
    if not np.isfinite(output).all():
        raise ValueError("coarsening produced nonfinite values; not retried")
    receipt.update(
        applied=True,
        status="applied",
        fraction=fraction,
        fit_rows=[int(i) for i in fit_rows],
        columns=fitted,
    )
    return torch.tensor(output, dtype=torch.float64), receipt

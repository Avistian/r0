"""Finite power-law rank codes with explicit fit population and tie semantics."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class KumoHighCardinalityPlan:
    stage: int
    column_counts: tuple[int, ...]
    category_counts: tuple[int, ...]
    exponent: float
    fit_scope: str
    ties: str
    allocation: str
    version: str = "kumo-high-cardinality-authored-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "kumo-high-cardinality-authored-v1"
            or type(self.stage) is not int
            or self.stage not in (1, 2, 3)
            or type(self.column_counts) is not tuple
            or not 1 <= len(self.column_counts) <= 3
            or len(set(self.column_counts)) != len(self.column_counts)
            or any(type(v) is not int or not 1 <= v <= 3 for v in self.column_counts)
            or type(self.category_counts) is not tuple
            or not 1 <= len(self.category_counts) <= 64
            or len(set(self.category_counts)) != len(self.category_counts)
            or any(type(v) is not int or not 201 <= v <= 4096 for v in self.category_counts)
            or type(self.exponent) not in (int, float)
            or not math.isfinite(self.exponent)
            or not 0 < self.exponent <= 8
            or self.fit_scope not in ("context", "population")
            or self.ties != "value-then-original-row-index"
            or self.allocation != "one-per-category-plus-largest-remainder-power-law"
        ):
            raise ValueError("high-cardinality coding requires explicit bounded authored laws")


def kumo_high_cardinality_from_dict(data: dict[str, Any]) -> KumoHighCardinalityPlan:
    values = gp_fields(data, KumoHighCardinalityPlan)
    for key in ("column_counts", "category_counts"):
        if type(values[key]) not in (tuple, list):
            raise ValueError("high-cardinality choices require sequences")
        values[key] = tuple(values[key])
    return KumoHighCardinalityPlan(**values)


def power_law_counts(rows: int, categories: int, exponent: float) -> NDArray[np.int64]:
    """Positive integer finite power-law adaptation; low ranks win remainder ties."""
    weights = np.arange(1, categories + 1, dtype=np.float64) ** -exponent
    shares = (rows - categories) * weights / weights.sum()
    extra = np.floor(shares).astype(np.int64)
    remaining = rows - categories - int(extra.sum())
    order = np.argsort(-(shares - extra), kind="stable")
    extra[order[:remaining]] += 1
    return extra + 1


def apply_kumo_high_cardinality(
    plan: KumoHighCardinalityPlan,
    inputs: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...],
    *,
    rng: np.random.Generator,
    limits: CausalLimits,
) -> tuple[torch.Tensor, tuple[TrainingFeature, ...], dict[str, Any]]:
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
        or 512 * inputs.numel() + 1024 * max(plan.category_counts) > limits.working_bytes
    ):
        raise ValueError("high-cardinality input exceeds bounded CPU geometry")
    if not torch.isfinite(inputs).all():
        raise ValueError("high-cardinality coding requires complete finite inputs")
    if (
        context_indices.dtype != torch.int64
        or context_indices.device.type != "cpu"
        or context_indices.ndim != 1
        or not 1 <= len(context_indices) <= len(inputs)
        or len(np.unique(context_indices.numpy())) != len(context_indices)
        or torch.any(context_indices < 0)
        or torch.any(context_indices >= len(inputs))
    ):
        raise ValueError("high-cardinality coding requires unique in-range context rows")
    eligible = [
        i for i in range(inputs.shape[1]) if not schema or schema[i].kind in ("continuous", "count")
    ]
    receipt: dict[str, Any] = dict(
        version=plan.version,
        applied=False,
        source_table_probability=0.05,
        fit_scope=plan.fit_scope,
        eligible_columns=eligible,
        columns=[],
        source_unspecified=(
            "count/exponent laws, fit scope, ties and integer allocation are authored"
        ),
    )
    if plan.stage == 1 or len(inputs) < 201:
        status = "stage-disabled" if plan.stage == 1 else "fewer-than-201-rows"
        return inputs.clone(), schema, {**receipt, "status": status, "table_draw": None}
    draw = float(rng.random())
    receipt["table_draw"] = draw
    if draw >= 0.05:
        return inputs.clone(), schema, {**receipt, "status": "gate-off"}
    count = int(rng.choice(plan.column_counts))
    receipt["requested_columns"] = count
    if count > len(eligible):
        return inputs.clone(), schema, {**receipt, "status": "insufficient-eligible-columns"}
    selected = tuple(int(c) for c in rng.choice(eligible, count, replace=False))
    fit_rows = context_indices.numpy() if plan.fit_scope == "context" else np.arange(len(inputs))
    values = inputs.numpy()
    output = values.copy()
    current_schema = list(schema or (TrainingFeature(),) * inputs.shape[1])
    fitted: list[dict[str, Any]] = []
    for column in selected:
        categories = int(rng.choice(plan.category_counts))
        if categories > len(fit_rows):
            fitted.append(
                dict(
                    column=column,
                    requested_categories=categories,
                    status="insufficient-fit-rows",
                    observed_categories=None,
                )
            )
            continue
        counts = power_law_counts(len(fit_rows), categories, plan.exponent)
        order = np.lexsort((fit_rows, values[fit_rows, column]))
        sorted_rows = fit_rows[order]
        # Last row of each category is its inclusive lexicographic boundary.
        edge_rows = sorted_rows[np.cumsum(counts)[:-1] - 1]
        edge_values = values[edge_rows, column]
        codes = np.zeros(len(inputs), dtype=np.int64)
        # Bounded logarithmic search without a rows-by-categories comparison matrix.
        all_rows = np.arange(len(inputs))
        low = np.zeros(len(inputs), dtype=np.int64)
        high = np.full(len(inputs), categories - 1, dtype=np.int64)
        while np.any(low < high):
            active = low < high
            middle = (low[active] + high[active]) // 2
            x = values[active, column]
            after = (x > edge_values[middle]) | (
                (x == edge_values[middle]) & (all_rows[active] > edge_rows[middle])
            )
            indices = np.flatnonzero(active)
            low[indices[after]] = middle[after] + 1
            high[indices[~after]] = middle[~after]
        codes[:] = low
        output[:, column] = codes
        current_schema[column] = TrainingFeature(
            "categorical", tuple(f"rank-{i}" for i in range(categories))
        )
        observed = np.bincount(codes[fit_rows], minlength=categories)
        if not np.array_equal(observed, counts) or np.any(observed == 0):
            raise ValueError("high-cardinality allocation invariant failed; not retried")
        fitted.append(
            dict(
                column=column,
                requested_categories=categories,
                status="applied",
                observed_categories=int(len(np.unique(codes))),
                fit_counts=counts.tolist(),
                edge_values=edge_values.tolist(),
                edge_rows=edge_rows.tolist(),
                ties=plan.ties,
                allocation=plan.allocation,
                exponent=plan.exponent,
            )
        )
    applied = any(f["status"] == "applied" for f in fitted)
    receipt.update(
        applied=applied,
        status="applied" if applied else "no-admitted-columns",
        fit_rows=[int(i) for i in fit_rows],
        columns=fitted,
    )
    return torch.tensor(output, dtype=torch.float64), tuple(current_schema), receipt

"""Finite P1/M2 feature categorization profiles with every undisclosed law explicit."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_conversion_math import boundary_labels
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class PaperCategorizationPlan:
    profile: str
    columns: tuple[int, ...]
    cardinalities: tuple[int, ...]
    fraction: tuple[float, float]
    shuffle_fraction: tuple[float, float]
    fit_scope: str
    replacement: bool
    version: str = "p1-m2-feature-categorization-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "p1-m2-feature-categorization-r0-v1"
            or self.profile not in ("p1", "m2")
            or type(self.columns) is not tuple
            or not 1 <= len(self.columns) <= 256
            or any(type(c) is not int or not 0 <= c < 256 for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or type(self.cardinalities) is not tuple
            or not 1 <= len(self.cardinalities) <= 64
            or any(type(k) is not int or not 2 <= k <= 1024 for k in self.cardinalities)
            or len(set(self.cardinalities)) != len(self.cardinalities)
            or self.fit_scope not in ("population", "context")
            or type(self.replacement) is not bool
        ):
            raise ValueError("paper categorization requires explicit bounded profile controls")
        for interval in (self.fraction, self.shuffle_fraction):
            if (
                type(interval) is not tuple
                or len(interval) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in interval)
                or not 0 <= interval[0] <= interval[1] <= 1
            ):
                raise ValueError("paper fraction intervals must be finite within [0,1]")
        if self.profile == "m2" and self.fraction != (1, 1):
            raise ValueError("M2 selected columns are explicit; fraction must be (1,1)")


def apply_paper_categorization(
    plan: PaperCategorizationPlan,
    values: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...],
    *,
    rng: np.random.Generator,
    limits: CausalLimits,
) -> tuple[torch.Tensor, tuple[TrainingFeature, ...], dict[str, Any]]:
    plan.__post_init__()
    rows, width = values.shape
    largest = max(plan.cardinalities)
    cells = rows * width
    retained = len(plan.columns) * largest
    if (
        max(plan.columns) >= width
        or 8 * cells + 16 * retained > limits.parameters
        or 64 * cells + 1024 * retained + 131072 > limits.working_bytes
    ):
        raise ValueError("paper categorization exceeds column/resource limits")
    declared = schema or (TrainingFeature(),) * width
    if any(declared[c].kind != "continuous" for c in plan.columns):
        raise ValueError("paper categorization requires continuous eligible columns")
    population = np.arange(rows) if plan.fit_scope == "population" else context_indices.numpy()
    if len(population) == 0 or (not plan.replacement and largest - 1 > len(population)):
        raise ValueError("paper categorization requires enough fitting rows")
    gate_probability = 0.2 if plan.profile == "p1" else 1.0
    gate = float(rng.random())
    fit: dict[str, Any] = {
        "profile": plan.profile,
        "table_probability": gate_probability,
        "table_draw": gate,
        "applied": False,
        "columns": [],
        "fit_scope": plan.fit_scope,
        "source_parameters": "fraction/count/shuffle/replacement policies explicitly authored",
    }
    if gate >= gate_probability:
        return values.clone(), declared, fit
    fraction = float(rng.uniform(*plan.fraction))
    shuffle_fraction = float(rng.uniform(*plan.shuffle_fraction))
    selected = [c for c in plan.columns if float(rng.random()) < fraction]
    output = values.clone()
    out_schema = list(declared)
    receipts: list[dict[str, Any]] = []
    for c in selected:
        k = plan.cardinalities[int(rng.integers(len(plan.cardinalities)))]
        indices = population[rng.choice(len(population), k - 1, replace=plan.replacement)]
        boundaries = values[indices.tolist(), c].numpy()
        labels = boundary_labels(values[:, c].numpy(), boundaries)
        shuffle_draw = float(rng.random())
        permutation = rng.permutation(k) if shuffle_draw < shuffle_fraction else np.arange(k)
        output[:, c] = torch.tensor(permutation[labels], dtype=torch.float64)
        out_schema[c] = TrainingFeature("categorical", tuple(f"category-{i}" for i in range(k)))
        receipts.append(
            {
                "column": c,
                "cardinality": k,
                "sampled_rows": indices.tolist(),
                "boundaries": boundaries.tolist(),
                "permutation": permutation.tolist(),
                "shuffle_draw": shuffle_draw,
            }
        )
    fit.update(
        applied=bool(selected),
        columns=receipts,
        fraction=fraction,
        shuffle_fraction=shuffle_fraction,
        fraction_law="uniform interval; independent Bernoulli inclusion of eligible columns",
        cardinality_law="uniform explicit catalog",
        fit_rows=population.tolist(),
        ties="strict-greater",
        replacement=plan.replacement,
        absent_classes="retained in declared vocabulary",
    )
    return output, tuple(out_schema), fit

"""Explicit sampled-value bucket binding; unspecified paper choices remain controls."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class SampledBinsPlan:
    columns: tuple[int, ...]
    cardinalities: tuple[int, ...]
    kind: Literal["categorical", "ordinal"] = "categorical"
    fit_scope: Literal["context", "population"] = "context"
    replacement: bool = True
    version: str = "sampled-value-feature-bins-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "sampled-value-feature-bins-r0-v1"
            or type(self.columns) is not tuple
            or not 1 <= len(self.columns) <= 256
            or any(type(c) is not int or not 0 <= c < 256 for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or type(self.cardinalities) is not tuple
            or not 1 <= len(self.cardinalities) <= 64
            or any(type(k) is not int or not 1 <= k <= 1024 for k in self.cardinalities)
            or len(set(self.cardinalities)) != len(self.cardinalities)
            or self.kind not in ("categorical", "ordinal")
            or self.fit_scope not in ("context", "population")
            or type(self.replacement) is not bool
        ):
            raise ValueError(
                "sampled bins require bounded distinct columns/cardinalities and explicit policies"
            )


def apply_sampled_bins(
    plan: SampledBinsPlan,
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
    retained = len(plan.columns) * (largest + 1)
    # Worst-case receipts/vocabularies and copies, before RNG or output allocation.
    if (
        max(plan.columns) >= width
        or 8 * cells + 16 * retained > limits.parameters
        or 64 * cells + 1024 * retained + 131072 > limits.working_bytes
    ):
        raise ValueError("sampled bins exceed column or aggregate resource limits")
    declared = schema or (TrainingFeature(),) * width
    if any(declared[c].kind != "continuous" for c in plan.columns):
        raise ValueError("sampled bins require continuous current features")
    population = (
        context_indices.numpy() if plan.fit_scope == "context" else np.arange(rows, dtype=np.int64)
    )
    if len(population) == 0 or (not plan.replacement and largest + 1 > len(population)):
        raise ValueError("sampled bins require enough fit rows for every declared cardinality")
    output = values.clone()
    out_schema = list(declared)
    receipts: list[dict[str, Any]] = []
    for column in plan.columns:
        k = plan.cardinalities[int(rng.integers(len(plan.cardinalities)))]
        chosen = population[rng.choice(len(population), size=k + 1, replace=plan.replacement)]
        raw_edges = values[chosen.tolist(), column].numpy()
        edges = np.sort(raw_edges)
        # Outer sampled endpoints are retained; tails belong to the extreme bucket.
        # Repeated interior edges preserve absent classes rather than collapsing them.
        labels = np.searchsorted(edges[1:-1], values[:, column].numpy(), side="right")
        output[:, column] = torch.tensor(labels, dtype=torch.float64)
        out_schema[column] = TrainingFeature(plan.kind, tuple(f"bin-{j}" for j in range(k)))
        receipts.append(
            {
                "column": column,
                "cardinality": k,
                "sampled_rows": chosen.tolist(),
                "sampled_edges": raw_edges.tolist(),
                "edges": edges.tolist(),
            }
        )
    return (
        output,
        tuple(out_schema),
        {
            "fit_scope": plan.fit_scope,
            "fit_rows": population.tolist(),
            "replacement": plan.replacement,
            "cardinality_law": "uniform-explicit-catalog",
            "ties": "right",
            "tails": "extreme-bucket",
            "columns": receipts,
        },
    )

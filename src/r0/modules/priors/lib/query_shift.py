"""Affine query covariate shifts with support-only calibration and replay custody."""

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
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.support_statistics import support_location_scale
from r0.modules.priors.lib.training_features import TrainingFeature

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class QueryShiftSpec:
    column: int
    multiplier: float = 1.0
    offset: float = 0.0
    coordinates: str = "support-scaled-offset"
    scale_floor: float = 1e-8
    version: str = "query-affine-shift-spec-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "query-affine-shift-spec-v1"
            or type(self.column) is not int
            or not 0 <= self.column < 256
            or any(not finite_number(v) for v in (self.multiplier, self.offset, self.scale_floor))
            or self.scale_floor <= 0
            or self.coordinates not in ("raw", "support-scaled-offset", "support-centered")
        ):
            raise ValueError("invalid query shift specification")


def query_shift_specs_from_dict(data: Any) -> tuple[QueryShiftSpec, ...]:
    if type(data) not in (list, tuple) or not 1 <= len(data) <= 256:
        raise ValueError("query shifts require a bounded nonempty array")
    result: list[QueryShiftSpec] = []
    for item in cast(list[Any], data):
        if type(item) is not dict:
            raise ValueError("query shift specification must be an object")
        result.append(QueryShiftSpec(**cast(dict[str, Any], item)))
    return tuple(result)


def apply_query_shifts(
    specs: tuple[QueryShiftSpec, ...],
    inputs: torch.Tensor,
    context_indices: torch.Tensor,
    query_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...] = (),
    *,
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if (
        type(specs) is not tuple
        or not 1 <= len(specs) <= 256
        or any(type(s) is not QueryShiftSpec for s in specs)
        or len({s.column for s in specs}) != len(specs)
        or type(inputs) is not torch.Tensor
        or inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 2 <= inputs.shape[0] <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or type(schema) is not tuple
        or any(type(f) is not TrainingFeature for f in schema)
        or (schema and len(schema) != inputs.shape[1])
        or any(
            s.column >= inputs.shape[1] or (schema and schema[s.column].kind != "continuous")
            for s in specs
        )
    ):
        raise ValueError("query shifts require bounded CPU float64 continuous columns")
    rows = len(inputs)
    for indices in (context_indices, query_indices):
        if (
            type(indices) is not torch.Tensor
            or indices.device.type != "cpu"
            or indices.dtype != torch.int64
            or indices.ndim != 1
            or not 1 <= len(indices) < rows
        ):
            raise ValueError("query shifts require nonempty support and query partitions")
    if type(limits) is not CausalLimits:
        raise ValueError("query shifts require explicit resource limits")
    if (
        8 * len(specs) + len(specs) * len(context_indices) > limits.parameters
        or 128 * inputs.numel() + 256 * rows + 8192 * len(specs) > limits.working_bytes
    ):
        raise GenerationResourceError("query shift workspace exceeds limits")
    context = [int(i) for i in context_indices]
    query = [int(i) for i in query_indices]
    if sorted(context + query) != list(range(rows)):
        raise ValueError("support and query indices must partition every row exactly once")
    if not bool(torch.isfinite(inputs).all()):
        raise ValueError("query shifts require finite inputs before masking")
    values = np.asarray(inputs.detach().numpy(), dtype=np.float64).copy()
    fits: list[dict[str, Any] | None] = []
    for spec in specs:
        mean, scale = 0.0, 1.0
        fit = None
        if spec.coordinates != "raw":
            sample = values[context, spec.column].copy()
            mean, std, scale = support_location_scale(sample, spec.scale_floor)
            fit = {
                "mean": mean,
                "population_std": std,
                "effective_scale": scale,
                "calibration_sha256": hashlib.sha256(sample.astype("<f8").tobytes()).hexdigest(),
            }
        source = values[query, spec.column]
        with np.errstate(over="ignore", invalid="ignore"):
            if spec.multiplier == 1 and spec.offset == 0:
                transformed = source.copy()
            elif spec.multiplier == 0:
                center = mean if spec.coordinates == "support-centered" else 0.0
                transformed = np.full_like(source, center + spec.offset * scale)
            elif spec.multiplier == 1:
                transformed = source + spec.offset * scale
            else:
                transformed = (
                    mean + spec.multiplier * (source - mean) + spec.offset * scale
                    if spec.coordinates == "support-centered"
                    else spec.multiplier * source + spec.offset * scale
                )
        if not np.isfinite(transformed).all():
            raise NumericalGenerationError("query shift output is nonfinite; no clipping or retry")
        values[query, spec.column] = transformed
        fits.append(fit)
    record = {
        "version": "query-affine-shift-fit-v1",
        "specs": [asdict(s) for s in specs],
        "context_rows": context,
        "query_rows": query,
        "fits": fits,
    }
    binding = hashlib.sha256(encode(record).encode())
    binding.update(str(tuple(inputs.shape)).encode())
    binding.update(np.asarray(inputs.detach().numpy(), dtype="<f8").tobytes())
    record["binding"] = binding.hexdigest()
    return torch.tensor(values), record

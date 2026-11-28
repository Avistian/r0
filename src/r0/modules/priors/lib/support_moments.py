"""Support-fitted location/scale and clipping, replayed before other observations."""

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.training_features import TrainingFeature

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class SupportMomentSpec:
    column: int
    standardize: bool = True
    clip_sigma: float | None = None
    scale_floor: float = 1e-8
    version: str = "support-moment-spec-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "support-moment-spec-v1"
            or type(self.column) is not int
            or not 0 <= self.column < 256
            or type(self.standardize) is not bool
            or type(self.scale_floor) not in (int, float)
            or not math.isfinite(self.scale_floor)
            or self.scale_floor <= 0
            or (
                self.clip_sigma is not None
                and (
                    type(self.clip_sigma) not in (int, float)
                    or not math.isfinite(self.clip_sigma)
                    or self.clip_sigma <= 0
                )
            )
            or (not self.standardize and self.clip_sigma is None)
        ):
            raise ValueError("invalid support moment specification")


def support_moment_specs_from_dict(data: Any) -> tuple[SupportMomentSpec, ...]:
    if type(data) not in (list, tuple) or not 1 <= len(data) <= 256:
        raise ValueError("support moments require a bounded nonempty array")
    specs: list[SupportMomentSpec] = []
    for item in cast(list[Any], data):
        if type(item) is not dict:
            raise ValueError("support moment specification must be an object")
        specs.append(SupportMomentSpec(**cast(dict[str, Any], item)))
    return tuple(specs)


def apply_support_moments(
    specs: tuple[SupportMomentSpec, ...],
    inputs: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...] = (),
    *,
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if (
        type(specs) is not tuple
        or not 1 <= len(specs) <= 256
        or any(type(s) is not SupportMomentSpec for s in specs)
        or len({s.column for s in specs}) != len(specs)
        or inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 1 <= inputs.shape[0] <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or not bool(torch.isfinite(inputs).all())
        or context_indices.device.type != "cpu"
        or context_indices.dtype != torch.int64
        or context_indices.ndim != 1
        or not 1 <= len(context_indices) <= len(inputs)
        or len(set(int(i) for i in context_indices)) != len(context_indices)
        or bool((context_indices < 0).any())
        or bool((context_indices >= len(inputs)).any())
        or type(schema) is not tuple
        or any(type(f) is not TrainingFeature for f in schema)
        or (schema and len(schema) != inputs.shape[1])
        or any(
            s.column >= inputs.shape[1] or (schema and schema[s.column].kind != "continuous")
            for s in specs
        )
    ):
        raise ValueError("support moments require finite continuous columns and valid context rows")
    if type(limits) is not CausalLimits or (
        8 * len(specs) + len(specs) * len(context_indices) > limits.parameters
        or 128 * inputs.numel() + 4096 * len(specs) > limits.working_bytes
    ):
        raise ValueError("support moment workspace exceeds limits")
    values = np.asarray(inputs.detach().numpy(), dtype=np.float64).copy()
    indices = np.asarray(context_indices.numpy(), dtype=np.int64)
    fits: list[dict[str, Any]] = []
    for spec in specs:
        sample = values[indices, spec.column].copy()
        magnitude = float(np.max(np.abs(sample)))
        normalized = sample / magnitude if magnitude else sample
        center = float(cast(np.float64, np.mean(normalized)))
        mean = magnitude * center
        std = magnitude * float(np.sqrt(cast(np.float64, np.mean((normalized - center) ** 2))))
        scale = max(std, spec.scale_floor)
        if not all(math.isfinite(v) for v in (mean, std, scale)):
            raise ValueError("support moment fit is nonfinite")
        lower = upper = None
        transformed = values[:, spec.column].copy()
        if spec.clip_sigma is not None:
            lower, upper = mean - spec.clip_sigma * scale, mean + spec.clip_sigma * scale
            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ValueError("support moment clipping bounds are nonfinite")
            transformed = np.clip(transformed, lower, upper)
        if spec.standardize:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                transformed = (transformed - mean) / scale
        if not np.isfinite(transformed).all():
            raise ValueError("support moment output is nonfinite")
        values[:, spec.column] = transformed
        fits.append(
            {
                "mean": mean,
                "population_std": std,
                "effective_scale": scale,
                "lower": lower,
                "upper": upper,
                "calibration_sha256": hashlib.sha256(sample.astype("<f8").tobytes()).hexdigest(),
            }
        )
    return torch.tensor(values), {
        "version": "support-moment-fit-v1",
        "scope": "context-only",
        "calibration_rows": [int(i) for i in context_indices],
        "specs": [asdict(s) for s in specs],
        "fits": fits,
    }

"""Support-observed imputation with original-mask and random-draw custody."""

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.training_features import TrainingFeature

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class ImputationSpec:
    column: int
    strategy: str = "mean"
    value: float = 0.0
    gaussian_scale: float = 1.0
    version: str = "support-imputation-spec-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "support-imputation-spec-v1"
            or type(self.column) is not int
            or not 0 <= self.column < 256
            or self.strategy not in ("mean", "median", "constant", "sampled-support", "gaussian")
            or any(
                type(x) not in (int, float) or not math.isfinite(x)
                for x in (self.value, self.gaussian_scale)
            )
            or self.gaussian_scale < 0
            or (self.strategy != "constant" and self.value != 0)
            or (self.strategy != "gaussian" and self.gaussian_scale != 1)
        ):
            raise ValueError("invalid support imputation specification")


def imputation_specs_from_dict(data: Any) -> tuple[ImputationSpec, ...]:
    if type(data) not in (list, tuple) or not 1 <= len(data) <= 256:
        raise ValueError("imputation requires a bounded nonempty array")
    result: list[ImputationSpec] = []
    for item in cast(list[Any], data):
        if type(item) is not dict:
            raise ValueError("imputation specification must be an object")
        result.append(ImputationSpec(**cast(dict[str, Any], item)))
    return tuple(result)


def impute_observation(
    specs: tuple[ImputationSpec, ...],
    inputs: torch.Tensor,
    mask: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...] = (),
    *,
    rng: np.random.Generator,
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if (
        type(specs) is not tuple
        or not 1 <= len(specs) <= 256
        or any(type(s) is not ImputationSpec for s in specs)
        or len({s.column for s in specs}) != len(specs)
        or inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 1 <= inputs.shape[0] <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or not bool(torch.isfinite(inputs).all())
        or mask.device.type != "cpu"
        or mask.dtype != torch.bool
        or mask.shape != inputs.shape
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
        or any(s.column >= inputs.shape[1] for s in specs)
    ):
        raise ValueError("imputation requires finite inputs, aligned mask and unique support rows")
    if type(limits) is not CausalLimits or (
        4 * inputs.numel() + 4 * len(specs) * len(context_indices) > limits.parameters
        or 128 * 1024 + 256 * inputs.numel() + 4096 * len(specs) > limits.working_bytes
    ):
        raise ValueError("imputation workspace exceeds limits")
    features = schema or (TrainingFeature(),) * inputs.shape[1]
    if any(
        features[s.column].kind != "continuous" and s.strategy in ("mean", "median", "gaussian")
        for s in specs
    ):
        raise ValueError("mean, median and Gaussian imputation require continuous columns")
    raw = np.asarray(inputs.detach().numpy(), dtype=np.float64)
    original_mask = np.asarray(mask.numpy(), dtype=np.bool_)
    indices = np.asarray(context_indices.numpy(), dtype=np.int64)
    binding = hashlib.sha256(str(raw.shape).encode())
    binding.update(raw.astype("<f8").tobytes())
    binding.update(original_mask.tobytes())
    binding.update(indices.astype("<i8").tobytes())
    with raw_transactions({"imputation": rng}, None) as (streams, _):
        active = streams["imputation"]
        initial = snapshot_generator(active)
        output, remaining = raw.copy(), original_mask.copy()
        fits: list[dict[str, Any]] = []
        for spec in specs:
            available = indices[~original_mask[indices, spec.column]]
            rows = np.flatnonzero(original_mask[:, spec.column])
            if not len(available) and spec.strategy != "constant":
                raise ValueError("imputation has no observed support values")
            sample = raw[available, spec.column]
            mean = std = None
            draws: list[float | int] = []
            if spec.strategy == "constant":
                filled = np.full(len(rows), spec.value, dtype=np.float64)
            elif spec.strategy == "sampled-support":
                chosen = active.integers(len(sample), size=len(rows))
                filled = sample[chosen]
                draws = [int(v) for v in chosen]
            else:
                magnitude = float(np.max(np.abs(sample)))
                normalized = sample / magnitude if magnitude else sample
                center = float(cast(np.float64, np.mean(normalized)))
                mean = magnitude * center
                std = magnitude * float(
                    np.sqrt(cast(np.float64, np.mean((normalized - center) ** 2)))
                )
                if spec.strategy == "median":
                    median = magnitude * float(cast(np.float64, np.median(normalized)))
                    filled = np.full(len(rows), median, dtype=np.float64)
                elif spec.strategy == "gaussian":
                    noise = active.normal(size=len(rows))
                    draws = [float(v) for v in noise]
                    with np.errstate(over="ignore", invalid="ignore"):
                        filled = mean + spec.gaussian_scale * std * noise
                else:
                    filled = np.full(len(rows), mean, dtype=np.float64)
            if not np.isfinite(filled).all():
                raise ValueError("imputation produced nonfinite values")
            feature = features[spec.column]
            if feature.kind != "continuous" and (
                np.any(filled < 0)
                or np.any(filled != np.floor(filled))
                or (feature.kind != "count" and np.any(filled >= len(feature.vocabulary)))
            ):
                raise ValueError("imputation value disagrees with typed feature schema")
            output[rows, spec.column] = filled
            remaining[rows, spec.column] = False
            fits.append(
                {
                    "column": spec.column,
                    "support_rows": [int(i) for i in available],
                    "filled_rows": [int(i) for i in rows],
                    "mean": mean,
                    "population_std": std,
                    "draws": draws,
                    "filled_values": [float(v) for v in filled],
                }
            )
        output[remaining] = np.nan
        record = {
            "version": "support-imputation-fit-v1",
            "scope": "observed-support-only",
            "specs": [asdict(s) for s in specs],
            "binding": binding.hexdigest(),
            "original_missing_cells": int(original_mask.sum()),
            "remaining_missing_cells": int(remaining.sum()),
            "fits": fits,
            "initial": asdict(initial),
            "final": asdict(snapshot_generator(active)),
        }
        return torch.tensor(output), torch.tensor(remaining), record


def observe_imputation(
    specs: tuple[ImputationSpec, ...],
    inputs: torch.Tensor,
    mask: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...],
    *,
    seed: int,
    source: dict[str, Any],
    limits: CausalLimits,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    keys = (seed, source["seed"], source["task_id"])
    if any(type(v) is not int or not 0 <= v < 2**63 for v in keys):
        raise ValueError("imputation identities require exact bounded integers")
    return impute_observation(
        specs,
        inputs,
        mask,
        context_indices,
        schema,
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x494D5055, *keys]))),
        limits=limits,
    )

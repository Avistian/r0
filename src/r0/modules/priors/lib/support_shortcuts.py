"""Declared synthetic label-conditioned shortcuts; never a learner preprocessing step."""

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
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.support_statistics import support_location_scale
from r0.modules.priors.lib.training_features import TrainingFeature

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class SupportShortcutPlan:
    columns: tuple[int, ...]
    strength: float = 1.0
    query_multiplier: float = 0.0
    noise_scale: float = 1.0
    scale_floor: float = 1e-8
    version: str = "r0-support-shortcut-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-support-shortcut-v1"
            or type(self.columns) is not tuple
            or not 1 <= len(self.columns) <= 256
            or any(type(c) is not int or not 0 <= c < 256 for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or any(
                not finite_number(v)
                for v in (self.strength, self.query_multiplier, self.noise_scale, self.scale_floor)
            )
            or self.strength < 0
            or not -1 <= self.query_multiplier <= 1
            or self.noise_scale < 0
            or self.scale_floor <= 0
        ):
            raise ValueError("invalid explicit support shortcut plan")


def apply_support_shortcuts(
    plan: SupportShortcutPlan,
    inputs: torch.Tensor,
    original_targets: torch.Tensor,
    context_indices: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    rng: np.random.Generator,
    task_type: str,
    schema: tuple[TrainingFeature, ...] = (),
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if (
        type(plan) is not SupportShortcutPlan
        or type(limits) is not CausalLimits
        or type(rng) is not np.random.Generator
        or task_type not in ("regression", "binary", "multiclass")
        or type(inputs) is not torch.Tensor
        or inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 2 <= inputs.shape[0] <= 20000
        or not 1 <= inputs.shape[1] <= 256
        or type(original_targets) is not torch.Tensor
        or original_targets.device.type != "cpu"
        or original_targets.dtype != (torch.float64 if task_type == "regression" else torch.int64)
        or original_targets.shape != (len(inputs),)
        or type(schema) is not tuple
        or any(type(f) is not TrainingFeature for f in schema)
        or schema
        and len(schema) != inputs.shape[1]
        or any(
            c >= inputs.shape[1] or schema and schema[c].kind != "continuous" for c in plan.columns
        )
    ):
        raise ValueError(
            "shortcuts require bounded CPU inputs, typed original labels and continuous columns"
        )
    for indices in (context_indices, query_indices):
        if (
            type(indices) is not torch.Tensor
            or indices.device.type != "cpu"
            or indices.dtype != torch.int64
            or indices.ndim != 1
            or not 1 <= len(indices) < len(inputs)
        ):
            raise ValueError("shortcuts require explicit nonempty support/query partitions")
    rows = len(inputs)
    if (
        8 * rows * len(plan.columns) > limits.parameters
        or 131072 + 256 * inputs.numel() + 512 * rows > limits.working_bytes
    ):
        raise GenerationResourceError("shortcut workspace exceeds limits")
    context, query = [int(i) for i in context_indices], [int(i) for i in query_indices]
    if sorted(context + query) != list(range(rows)):
        raise ValueError("shortcut support/query must partition every original row")
    if not torch.isfinite(inputs).all() or not torch.isfinite(original_targets).all():
        raise ValueError("shortcuts require complete finite inputs and original labels")
    if task_type != "regression" and (
        (original_targets < 0).any() or (original_targets >= 1024).any()
    ):
        raise ValueError("shortcut class codes require original vocabulary order in 0..1023")
    x = inputs.detach().numpy().copy()
    y = original_targets.detach().numpy().astype(np.float64, copy=True)
    sample = y[context]
    mean, std, scale = support_location_scale(sample, plan.scale_floor)
    calibration = {
        "mean": mean,
        "population_std": std,
        "effective_scale": scale,
        "indices": context,
        "sha256": hashlib.sha256(sample.astype("<f8").tobytes()).hexdigest(),
    }
    binding = record_fingerprint(
        (
            asdict(plan),
            task_type,
            [asdict(f) for f in schema],
            context,
            query,
            hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
            hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
        )
    )
    with raw_transactions({"shortcut": rng}, None) as (streams, _):
        active = streams["shortcut"]
        initial = snapshot_generator(active)
        noise = (
            active.normal(size=(rows, len(plan.columns)))
            if plan.noise_scale
            else np.zeros((rows, len(plan.columns)))
        )
        with np.errstate(over="ignore", invalid="ignore"):
            driver = (y - mean) / scale
            coefficient = np.full(rows, plan.strength)
            coefficient[query] *= plan.query_multiplier
            values = coefficient[:, None] * driver[:, None] + plan.noise_scale * noise
        if not np.isfinite(values).all():
            raise NumericalGenerationError("nonfinite shortcut output; no clipping or retry")
        x[:, plan.columns] = values
        return torch.tensor(x), {
            "plan": asdict(plan),
            "calibration": calibration,
            "binding": binding,
            "driver": "original-source-targets",
            "class_convention": "source-vocabulary-index" if task_type != "regression" else None,
            "raw_noise": noise.tolist(),
            "initial": asdict(initial),
            "final": asdict(snapshot_generator(active)),
        }


def support_shortcut_from_dict(data: Any) -> SupportShortcutPlan:
    if type(data) is not dict:
        raise ValueError("shortcut plan requires an object")
    values = dict(cast(dict[str, Any], data))
    columns = values.get("columns", ())
    if type(columns) not in (tuple, list) or not 1 <= len(columns) <= 256:
        raise ValueError("shortcut columns require a bounded array")
    values["columns"] = tuple(columns)
    return SupportShortcutPlan(**values)

"""Support-normalized shared latent factors for regression observations."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.support_statistics import support_location_scale
from r0.modules.priors.lib.training_features import TrainingFeature

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class LatentConfoundingPlan:
    columns: tuple[int, ...]
    feature_loadings: tuple[tuple[float, ...], ...]
    target_loadings: tuple[float, ...]
    latent_family: str = "gaussian"
    df: float = 3.0
    relative_to_support: bool = True
    scale_floor: float = 1e-8
    version: str = "latent-confounding-plan-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "latent-confounding-plan-v1"
            or type(self.columns) is not tuple
            or not 1 <= len(self.columns) <= 256
            or any(type(c) is not int or not 0 <= c < 256 for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or type(self.feature_loadings) is not tuple
            or not 1 <= len(self.feature_loadings) <= 16
            or any(
                type(row) is not tuple
                or len(row) != len(self.columns)
                or any(not finite_number(v) for v in row)
                for row in self.feature_loadings
            )
            or type(self.target_loadings) is not tuple
            or len(self.target_loadings) != len(self.feature_loadings)
            or any(not finite_number(v) for v in self.target_loadings)
            or self.latent_family not in ("gaussian", "laplace", "student-t")
            or not finite_number(self.df)
            or self.df <= 0
            or self.latent_family != "student-t"
            and self.df != 3.0
            or type(self.relative_to_support) is not bool
            or not finite_number(self.scale_floor)
            or self.scale_floor <= 0
        ):
            raise ValueError("invalid bounded latent confounding plan")


def latent_confounding_from_dict(data: Any) -> LatentConfoundingPlan:
    if type(data) is not dict:
        raise ValueError("latent confounding requires an object")
    raw = dict(cast(dict[str, Any], data))
    for field in ("columns", "target_loadings", "feature_loadings"):
        if type(raw.get(field)) not in (list, tuple):
            raise ValueError("latent confounding requires explicit loading arrays")
        raw[field] = tuple(raw[field])
    if len(raw["feature_loadings"]) > 16 or len(raw["columns"]) > 256:
        raise ValueError("latent confounding loading arrays exceed bounds")
    if any(type(row) not in (list, tuple) for row in raw["feature_loadings"]):
        raise ValueError("latent confounding requires rows of feature loadings")
    raw["feature_loadings"] = tuple(tuple(row) for row in raw["feature_loadings"])
    return LatentConfoundingPlan(**raw)


def apply_latent_confounding(
    plan: LatentConfoundingPlan,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    context_indices: torch.Tensor,
    *,
    rng: np.random.Generator,
    task_type: str,
    schema: tuple[TrainingFeature, ...] = (),
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if (
        type(plan) is not LatentConfoundingPlan
        or type(limits) is not CausalLimits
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
        or type(context_indices) is not torch.Tensor
        or context_indices.device.type != "cpu"
        or context_indices.dtype != torch.int64
        or context_indices.ndim != 1
        or not 1 <= len(context_indices) < len(inputs)
        or type(schema) is not tuple
        or any(type(f) is not TrainingFeature for f in schema)
        or (schema and len(schema) != inputs.shape[1])
        or any(
            c >= inputs.shape[1] or (schema and schema[c].kind != "continuous")
            for c in plan.columns
        )
    ):
        raise ValueError(
            "confounding requires CPU float64 regression and continuous feature columns"
        )
    rows, factors = len(inputs), len(plan.target_loadings)
    if (
        rows * factors + factors * (len(plan.columns) + 1) > limits.parameters
        or 131072 + 256 * inputs.numel() + 1024 * rows * (factors + 1) > limits.working_bytes
    ):
        raise GenerationResourceError("latent confounding workspace exceeds limits")
    support = [int(i) for i in context_indices]
    if len(set(support)) != len(support) or min(support) < 0 or max(support) >= rows:
        raise ValueError("confounding requires unique in-range support rows")
    if not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(targets).all()):
        raise ValueError("confounding requires finite complete buffers before masking")
    x = np.asarray(inputs.detach().numpy(), dtype=np.float64).copy()
    y = np.asarray(targets.detach().numpy(), dtype=np.float64).copy()
    scales = [1.0] * len(plan.columns)
    target_scale = 1.0
    if plan.relative_to_support:
        scales = [support_location_scale(x[support, c], plan.scale_floor)[2] for c in plan.columns]
        target_scale = support_location_scale(y[support], plan.scale_floor)[2]
    binding = hashlib.sha256(encode((asdict(plan), support, tuple(inputs.shape))).encode())
    binding.update(x.astype("<f8").tobytes())
    binding.update(y.astype("<f8").tobytes())
    with raw_transactions({"confounder": rng}, None) as (streams, _):
        active = streams["confounder"]
        initial = snapshot_generator(active)
        raw = (
            active.normal(size=(rows, factors))
            if plan.latent_family == "gaussian"
            else active.laplace(size=(rows, factors))
            if plan.latent_family == "laplace"
            else active.standard_t(plan.df, size=(rows, factors))
        )
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite latent factor; no retry")
        latent = np.empty_like(raw)
        fits: list[dict[str, float]] = []
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for k in range(factors):
                mean, std, scale = support_location_scale(raw[support, k], plan.scale_floor)
                latent[:, k] = (raw[:, k] - mean) / scale
                fits.append({"mean": mean, "population_std": std, "effective_scale": scale})
            x[:, list(plan.columns)] += (latent @ np.asarray(plan.feature_loadings)) * np.asarray(
                scales
            )
            y += (latent @ np.asarray(plan.target_loadings)) * target_scale
        if not np.isfinite(latent).all() or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("nonfinite confounded output; no clipping or retry")
        return (
            torch.tensor(x),
            torch.tensor(y),
            {
                "plan": asdict(plan),
                "binding": binding.hexdigest(),
                "support_rows": support,
                "raw_latent": raw.tolist(),
                "latent_fits": fits,
                "feature_scales": scales,
                "target_scale": target_scale,
                "initial": asdict(initial),
                "final": asdict(snapshot_generator(active)),
            },
        )


def observe_confounding(
    plan: LatentConfoundingPlan,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    context_indices: torch.Tensor,
    schema: tuple[TrainingFeature, ...],
    *,
    task_type: str,
    seed: int,
    source: dict[str, Any],
    source_origin: str,
    limits: CausalLimits,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    keys = (seed, source["seed"], source["task_id"])
    if any(type(v) is not int or not 0 <= v < 2**63 for v in keys):
        raise ValueError("confounding identities require bounded exact integers")
    if source_origin not in ("adapter-v1", "native-variable-v1"):
        raise ValueError("confounding requires original target origin")
    x, y, record = apply_latent_confounding(
        plan,
        inputs,
        targets,
        context_indices,
        schema=schema,
        task_type=task_type,
        limits=limits,
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x434F4E46, *keys]))),
    )
    record["source_target_origin"] = source_origin
    return x, y, record

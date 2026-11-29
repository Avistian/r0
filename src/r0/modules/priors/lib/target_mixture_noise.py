"""Explicit additive location-scale mixtures for regression observations."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import raw_transactions


@dataclass(frozen=True, slots=True)
class TargetNoiseComponent:
    weight: float
    location: float = 0.0
    scale: float = 1.0
    family: str = "gaussian"
    df: float = 3.0

    def __post_init__(self) -> None:
        if (
            any(not finite_number(v) for v in (self.weight, self.location, self.scale, self.df))
            or not 0 <= self.weight <= 1
            or self.scale < 0
            or self.df <= 0
            or self.family not in ("gaussian", "laplace", "student-t", "point")
            or self.family != "student-t"
            and self.df != 3.0
            or self.family == "point"
            and self.scale != 0
        ):
            raise ValueError("invalid target mixture component")


@dataclass(frozen=True, slots=True)
class TargetMixtureNoisePlan:
    components: tuple[TargetNoiseComponent, ...]
    version: str = "r0-target-mixture-noise-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-target-mixture-noise-v1"
            or type(self.components) is not tuple
            or not 1 <= len(self.components) <= 128
            or any(type(c) is not TargetNoiseComponent for c in self.components)
            or not math.isclose(
                math.fsum(c.weight for c in self.components), 1.0, rel_tol=0, abs_tol=1e-12
            )
        ):
            raise ValueError(
                "target mixture requires 1..128 components with weights summing to one"
            )


def target_mixture_from_dict(raw: dict[str, Any]) -> TargetMixtureNoisePlan:
    if set(raw) != {"version", "components"} or type(raw["components"]) not in (list, tuple):
        raise ValueError("target mixture fields differ")
    if not 1 <= len(raw["components"]) <= 128:
        raise ValueError("target mixture requires bounded component count")
    components: list[TargetNoiseComponent] = []
    for value in raw["components"]:
        if type(value) is not dict or set(cast(dict[str, Any], value)) - {
            "weight",
            "location",
            "scale",
            "family",
            "df",
        }:
            raise ValueError("target mixture component fields differ")
        components.append(TargetNoiseComponent(**cast(dict[str, Any], value)))
    return TargetMixtureNoisePlan(tuple(components), raw["version"])


def draw_target_mixture(
    plan: TargetMixtureNoisePlan,
    targets: NDArray[Any],
    *,
    classes: int,
    probabilities: NDArray[np.float64] | None,
    rng: np.random.Generator,
    limits: CausalLimits,
) -> tuple[NDArray[np.float64], None, dict[str, Any]]:
    if (
        type(plan) is not TargetMixtureNoisePlan
        or type(limits) is not CausalLimits
        or type(classes) is not int
        or classes != 0
        or probabilities is not None
        or type(targets) is not np.ndarray
        or targets.dtype != np.float64
        or targets.ndim != 1
        or not 1 <= len(targets) <= 20000
        or not np.isfinite(targets).all()
    ):
        raise ValueError("target mixture requires bounded finite float64 regression targets")
    rows, count = len(targets), len(plan.components)
    if count * 5 > limits.parameters or 131072 + 512 * rows + 1024 * count > limits.working_bytes:
        raise GenerationResourceError("target mixture exceeds parameter or workspace limits")
    digest = hashlib.sha256(json.dumps(asdict(plan), sort_keys=True).encode())
    digest.update(str((targets.shape, targets.dtype.str)).encode())
    digest.update(np.ascontiguousarray(targets).tobytes())
    weights = np.asarray([c.weight for c in plan.components], dtype=np.float64)
    # Only roundoff-size deviations were admitted above; retain requested weights in the plan.
    cumulative = np.cumsum(weights / math.fsum(float(v) for v in weights))
    cumulative[-1] = 1.0
    with raw_transactions({"target-mixture": rng}, None) as (streams, _):
        active = streams["target-mixture"]
        initial = snapshot_generator(active)
        uniforms = active.random(rows)
        selected = np.searchsorted(cumulative, uniforms, side="right")
        innovations = np.zeros(rows, dtype=np.float64)
        perturbations = np.empty(rows, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            for index, component in enumerate(plan.components):
                indices = np.flatnonzero(selected == index)
                n = len(indices)
                if not n:
                    continue
                draws = (
                    active.normal(size=n)
                    if component.family == "gaussian"
                    else active.laplace(size=n)
                    if component.family == "laplace"
                    else active.standard_t(component.df, size=n)
                    if component.family == "student-t"
                    else np.zeros(n, dtype=np.float64)
                )
                innovations[indices] = draws
                perturbations[indices] = component.location + component.scale * draws
            result = targets + perturbations
        if not np.isfinite(innovations).all() or not np.isfinite(result).all():
            raise ValueError("nonfinite target mixture; no clipping or retry")
        return (
            result,
            None,
            {
                "plan": asdict(plan),
                "binding": digest.hexdigest(),
                "initial": asdict(initial),
                "final": asdict(snapshot_generator(active)),
                "events": rows,
                "changed": int(np.count_nonzero(result != targets)),
                "draws": {
                    "uniforms": uniforms.tolist(),
                    "components": selected.tolist(),
                    "innovations": innovations.tolist(),
                    "component_counts": np.bincount(selected, minlength=count).tolist(),
                },
            },
        )

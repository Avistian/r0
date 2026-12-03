"""Additional target observation noise, independent of latent-mechanism sampling."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import (
    GenerationResourceError,
    NumericalGenerationError,
)
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.target_mixture_noise import (
    TargetMixtureNoisePlan,
    draw_target_mixture,
    target_mixture_from_dict,
)

_DEFAULT = CausalLimits()


@dataclass(frozen=True, slots=True)
class TargetNoisePlan:
    kind: str
    scale: float = 1.0
    probability: float = 0.0
    df: float = 3.0
    heteroscedasticity: float = 0.0
    transition: tuple[tuple[float, ...], ...] = ()
    version: str = "r0-target-noise-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-target-noise-v1"
            or self.kind
            not in (
                "gaussian",
                "laplace",
                "student-t",
                "uniform-replacement",
                "symmetric-flip",
                "transition",
            )
            or any(
                not finite_number(v)
                for v in (self.scale, self.probability, self.df, self.heteroscedasticity)
            )
            or self.scale < 0
            or self.heteroscedasticity < 0
            or self.df <= 0
            or not 0 <= self.probability <= 1
            or type(self.transition) is not tuple
            or len(self.transition) > 1000
        ):
            raise ValueError("invalid bounded target noise plan")
        if self.kind in ("gaussian", "laplace", "student-t"):
            if self.probability or self.transition or self.kind != "student-t" and self.df != 3:
                raise ValueError("unused regression target noise controls")
        else:
            if self.scale != 1 or self.df != 3 or self.heteroscedasticity != 0:
                raise ValueError("label corruption does not use numeric noise controls")
            if self.kind == "transition":
                k = len(self.transition)
                if (
                    not k
                    or self.probability
                    or any(
                        type(row) is not tuple
                        or len(row) != k
                        or any(not finite_number(v) or not 0 <= v <= 1 for v in row)
                        or not math.isclose(math.fsum(row), 1, rel_tol=0, abs_tol=1e-12)
                        for row in self.transition
                    )
                ):
                    raise ValueError("transition must be a square row-stochastic matrix")
            elif self.transition:
                raise ValueError("unused label transition matrix")


def target_noise_from_dict(data: object) -> TargetNoisePlan | TargetMixtureNoisePlan:
    if type(data) is not dict:
        raise ValueError("target noise requires an object")
    fields = dict(cast(dict[str, Any], data))
    if fields.get("version") == "r0-target-mixture-noise-v1":
        return target_mixture_from_dict(fields)
    if "transition" in fields:
        value = fields["transition"]
        if type(value) not in (list, tuple) or any(type(row) not in (list, tuple) for row in value):
            raise ValueError("transition requires an array of rows")
        fields["transition"] = tuple(tuple(row) for row in value)
    return TargetNoisePlan(**fields)


def draw_target_noise(
    plan: TargetNoisePlan | TargetMixtureNoisePlan,
    targets: NDArray[Any],
    *,
    classes: int,
    probabilities: NDArray[np.float64] | None,
    rng: np.random.Generator,
    limits: CausalLimits = _DEFAULT,
) -> tuple[NDArray[Any], NDArray[np.float64] | None, dict[str, Any]]:
    if isinstance(plan, TargetMixtureNoisePlan):
        return draw_target_mixture(
            plan, targets, classes=classes, probabilities=probabilities, rng=rng, limits=limits
        )
    if (
        type(plan) is not TargetNoisePlan
        or type(limits) is not CausalLimits
        or type(targets) is not np.ndarray
        or targets.ndim != 1
        or not 1 <= len(targets) <= 20000
        or type(classes) is not int
        or not 0 <= classes <= 1000
    ):
        raise ValueError("target observation requires bounded one-dimensional targets")
    rows = len(targets)
    if 65536 + 64 * (rows * max(classes, 1) + classes * classes) > limits.working_bytes:
        raise GenerationResourceError("target observation workspace exceeds limits")
    if classes * classes + sum(len(r) for r in plan.transition) > limits.parameters:
        raise GenerationResourceError("target observation parameters exceed limits")
    regression = plan.kind in ("gaussian", "laplace", "student-t")
    if (
        regression != (classes == 0)
        or targets.dtype != (np.float64 if regression else np.int64)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("target noise kind and target encoding differ")
    if classes and (np.any(targets < 0) or np.any(targets >= classes)):
        raise ValueError("label codes lie outside declared vocabulary")
    if probabilities is not None and (
        not classes
        or type(probabilities) is not np.ndarray
        or probabilities.dtype != np.float64
        or probabilities.shape != (rows, classes)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("source label probabilities must match declared vocabulary")
    if plan.kind == "symmetric-flip" and classes < 2:
        raise ValueError("symmetric flip requires at least two classes")
    if plan.kind == "transition" and len(plan.transition) != classes:
        raise ValueError("transition width differs from declared class count")
    digest = hashlib.sha256(json.dumps(asdict(plan), sort_keys=True).encode())
    digest.update(
        str((targets.shape, targets.dtype.str, classes, probabilities is not None)).encode()
    )
    digest.update(np.ascontiguousarray(targets).tobytes())
    if probabilities is not None:
        digest.update(np.ascontiguousarray(probabilities).tobytes())
    with raw_transactions({"target-noise": rng}, None) as (streams, _):
        active = streams["target-noise"]
        initial = snapshot_generator(active)
        result_probabilities = None
        if regression:
            noise = (
                active.normal(size=rows)
                if plan.kind == "gaussian"
                else active.laplace(size=rows)
                if plan.kind == "laplace"
                else active.standard_t(plan.df, size=rows)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                result = (
                    targets.copy()
                    if plan.scale == 0
                    else (
                        targets
                        + plan.scale * (1 + plan.heteroscedasticity * np.abs(targets)) * noise
                    )
                )
            events = rows
        else:
            matrix = (
                np.asarray(plan.transition)
                if plan.kind == "transition"
                else np.eye(classes) * (1 - plan.probability)
                + (
                    np.full((classes, classes), plan.probability / classes)
                    if plan.kind == "uniform-replacement"
                    else (1 - np.eye(classes)) * (plan.probability / (classes - 1))
                )
            )
            if plan.kind == "transition":
                uniforms = active.random(rows)
                result = (
                    (uniforms[:, None] >= np.cumsum(matrix[targets], axis=1)[:, :-1])
                    .sum(axis=1)
                    .astype(np.int64)
                )
                events = rows
            else:
                replace_mask = active.random(rows) < plan.probability
                replacements = active.integers(
                    classes if plan.kind == "uniform-replacement" else classes - 1, size=rows
                )
                if plan.kind == "symmetric-flip":
                    replacements = replacements + (replacements >= targets)
                result = np.where(replace_mask, replacements, targets)
                events = int(replace_mask.sum())
            if probabilities is not None:
                result_probabilities = probabilities @ matrix
        if not np.isfinite(result).all():
            raise NumericalGenerationError("nonfinite observed targets; no clipping or retry")
        return (
            result,
            result_probabilities,
            {
                "plan": asdict(plan),
                "binding": digest.hexdigest(),
                "initial": asdict(initial),
                "final": asdict(snapshot_generator(active)),
                "events": events,
                "changed": int(np.count_nonzero(result != targets)),
            },
        )

"""Explicit global dataset geometry hyperlaws with retained invalid proposals."""

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.priors.lib.representatives import record_fingerprint


@dataclass(frozen=True, slots=True)
class GeometryScalarLaw:
    family: str
    parameters: tuple[float, ...]
    conversion: str

    def __post_init__(self) -> None:
        if (
            self.family not in ("normal", "uniform", "beta")
            or type(self.parameters) is not tuple
            or len(self.parameters) != (4 if self.family == "beta" else 2)
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e12
                for v in self.parameters
            )
            or self.conversion not in ("identity", "floor", "nearest-even")
        ):
            raise ValueError("geometry scalar law requires explicit bounded parameters/conversion")
        a, b = self.parameters[:2]
        if self.family == "normal" and b <= 0 or self.family == "uniform" and a >= b:
            raise ValueError("normal scale/uniform interval must be positive")
        if self.family == "beta" and (
            not 1e-6 <= a <= 1e6 or not 1e-6 <= b <= 1e6 or self.parameters[2] >= self.parameters[3]
        ):
            raise ValueError(
                "beta geometry requires positive bounded shapes and increasing affine interval"
            )


@dataclass(frozen=True, slots=True)
class GeometryParameter:
    laws: tuple[GeometryScalarLaw, ...]
    weights: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.laws) is not tuple
            or not 1 <= len(self.laws) <= 16
            or any(type(law) is not GeometryScalarLaw for law in self.laws)
            or type(self.weights) is not tuple
            or len(self.weights) != len(self.laws)
            or any(type(v) is not int or not 1 <= v <= 10**9 for v in self.weights)
        ):
            raise ValueError(
                "geometry parameters require bounded law catalogs and positive weights"
            )


@dataclass(frozen=True, slots=True)
class DatasetGeometryPlan:
    rows: GeometryParameter
    features: GeometryParameter
    context_fraction: GeometryParameter
    minimum_context: int
    minimum_query: int
    signal_policy: str
    version: str = "dataset-geometry-hyperpriors-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "dataset-geometry-hyperpriors-r0-v1"
            or any(
                type(v) is not GeometryParameter
                for v in (self.rows, self.features, self.context_fraction)
            )
            or any(
                type(v) is not int or not 1 <= v <= 1024
                for v in (self.minimum_context, self.minimum_query)
            )
            or self.signal_policy != "all-features-active"
            or any(
                law.conversion == "identity"
                for parameter in (self.rows, self.features)
                for law in parameter.laws
            )
            or any(law.conversion != "identity" for law in self.context_fraction.laws)
        ):
            raise ValueError(
                "dataset geometry requires explicit count/fraction laws and signal policy"
            )


@dataclass(frozen=True, slots=True)
class GeometryDraw:
    name: str
    law_index: int
    law: GeometryScalarLaw
    raw: float
    value: int | float


@dataclass(frozen=True, slots=True)
class SampledDatasetGeometry:
    template: p.LinearRecipe
    plan: DatasetGeometryPlan
    seed: int
    task_id: int
    draws: tuple[GeometryDraw, ...]
    task: p.LinearRecipe | None
    status: str
    reason: str | None
    version: str = "sampled-dataset-geometry-r0-v1"


def _draw(parameter: GeometryParameter, name: str, seed: int, task_id: int) -> GeometryDraw:
    def stream(role: str) -> np.random.Generator:
        key = int(record_fingerprint(("dataset-geometry-r0-v1", seed, task_id, name, role)), 16)
        return np.random.default_rng(key)

    weights = np.asarray(parameter.weights, dtype=np.float64)
    index = int(stream("law").choice(len(weights), p=weights / weights.sum()))
    law = parameter.laws[index]
    rng = stream("value")
    a, b = law.parameters[:2]
    if law.family == "normal":
        raw = float(rng.normal(a, b))
    elif law.family == "uniform":
        raw = float(rng.uniform(a, b))
    else:
        low, high = law.parameters[2:]
        unit = float(rng.beta(a, b))
        raw = low + (high - low) * unit
    value = (
        math.floor(raw)
        if law.conversion == "floor"
        else round(raw)
        if law.conversion == "nearest-even"
        else raw
    )
    return GeometryDraw(name, index, law, raw, value)


def sample_dataset_geometry(
    template: p.LinearRecipe,
    plan: DatasetGeometryPlan,
    *,
    seed: int,
    task_id: int,
) -> SampledDatasetGeometry:
    """Draw all declared global controls once; retain invalid draws without clipping/retry.

    Task type/class count, noise and separation stay explicit in the template.
    Counts apply to continuous features; categorical composition is a separate API.
    """
    if (
        type(template) is not p.LinearRecipe
        or type(plan) is not DatasetGeometryPlan
        or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id))
    ):
        raise ValueError("dataset geometry requires its exact template/plan and bounded identity")
    draws = tuple(
        _draw(getattr(plan, name), name, seed, task_id)
        for name in ("rows", "features", "context_fraction")
    )
    values = {draw.name: draw.value for draw in draws}
    rows, width, fraction = (
        int(values["rows"]),
        int(values["features"]),
        float(values["context_fraction"]),
    )
    context = math.floor(rows * fraction)
    reason = None
    if not 16 <= rows <= 4096 or not 1 <= width <= 64:
        reason = "sampled rows/features outside bounded 16..4096 / 1..64 geometry"
    elif not 0 < fraction < 1:
        reason = "sampled context fraction must be strictly between zero and one"
    elif context < plan.minimum_context or rows - context < plan.minimum_query:
        reason = "sampled split does not meet explicit context/query minima"
    task = (
        None
        if reason
        else replace(
            template,
            rows=rows,
            features=width,
            signal_features=width,
            active_features=width,
            context_rows=context,
        )
    )
    return SampledDatasetGeometry(
        template, plan, seed, task_id, draws, task, "refused" if reason else "ready", reason
    )


def dataset_geometry_request(template: RunRequest, sample: SampledDatasetGeometry) -> RunRequest:
    """Bind one retained proposal to one global task ID, preserving sampled families."""
    if type(template) is not RunRequest or type(sample) is not SampledDatasetGeometry:
        raise ValueError("geometry request requires a run template and retained proposal")
    expected = sample_dataset_geometry(
        sample.template, sample.plan, seed=sample.seed, task_id=sample.task_id
    )
    if expected != sample:
        raise ValueError("geometry proposal differs from exact replay")
    if sample.task is None:
        raise ValueError(f"refused geometry proposal: {sample.reason}")
    if template.recipe != sample.template or template.construction is not None:
        raise ValueError(
            "geometry adapter requires matching linear task envelope without graph construction"
        )
    return replace(template, recipe=sample.task, seed=sample.seed, start=sample.task_id, count=1)


def verify_dataset_geometry(
    receipt: dict[str, Any],
    template: p.LinearRecipe,
    plan: DatasetGeometryPlan,
    *,
    seed: int,
    task_id: int,
) -> SampledDatasetGeometry:
    expected = sample_dataset_geometry(template, plan, seed=seed, task_id=task_id)
    if json.dumps(receipt, sort_keys=True, allow_nan=False) != json.dumps(
        asdict(expected), sort_keys=True, allow_nan=False
    ):
        raise ValueError("dataset geometry receipt differs from replay")
    return expected

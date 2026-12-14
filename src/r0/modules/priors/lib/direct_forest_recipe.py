"""Source-bound standalone direct forests with explicit ordered-row ownership."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.linear_versions import FP32_LINEAR
from r0.modules.priors.lib.mixed_feature_population import (
    MixedFeaturePlan,
    MixedFeaturePopulation,
    sample_mixed_features,
)
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_forest_plan import (
    RecursiveForestPlan,
    recursive_effective_limits,
)
from r0.modules.priors.lib.recursive_forest_sampling import (
    SampledRecursiveForest,
    sample_recursive_forest,
)
from r0.modules.priors.lib.representatives import record_fingerprint


def direct_forest_stream(seed: int, task_id: int, role: str) -> np.random.Generator:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("direct forest identity requires exact nonnegative integers below 2**63")
    return np.random.default_rng(
        int(record_fingerprint(("direct-forest-task-r0-v1", seed, task_id, role)), 16)
    )


@dataclass(frozen=True, slots=True)
class DirectForestRecipe:
    plan: RecursiveForestPlan = RecursiveForestPlan()
    features: MixedFeaturePlan = MixedFeaturePlan()
    rows: int = 64
    context_rows: int = 48
    split: int = 0
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "direct-forest-task-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "direct-forest-task-request-r0-v1"
            or type(self.plan) is not RecursiveForestPlan
            or type(self.features) is not MixedFeaturePlan
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
            or self.plan.fp32 != self.features.fp32
            or self.plan.output_width != 1
            or any(type(v) is not int for v in (self.rows, self.context_rows, self.split))
            or not 16 <= self.rows <= 20000
            or not 1 <= self.context_rows < self.rows
            or not 0 <= self.split < 2**63
            or self.plan.lifecycle == "fresh-forest-per-row"
            and self.plan.populations != self.rows
        ):
            raise ValueError("invalid direct forest task request or row ownership")
        self.admit()
        self.task.__post_init__()

    @staticmethod
    def bind_precision(task: LinearRecipe, fields: dict[str, Any]) -> None:
        if task.version != FP32_LINEAR:
            return
        for key, legacy, single in (
            ("plan", "recursive-forest-plan-v1", "recursive-forest-plan-fp32-v1"),
            ("features", "mitra-mixed-feature-plan-r0-v1", "mitra-mixed-feature-plan-fp32-v1"),
        ):
            item = fields.setdefault(key, {})
            if isinstance(item, dict):
                controls = cast(dict[str, Any], item)
                if controls.get("version", legacy) == legacy:
                    controls["version"] = single

    @property
    def task(self) -> LinearRecipe:
        classes = self.plan.classes
        return LinearRecipe(
            version=FP32_LINEAR if self.plan.fp32 else "linear-v1",
            rows=self.rows,
            context_rows=self.context_rows,
            split=self.split,
            features=self.plan.input_width,
            signal_features=self.plan.input_width,
            active_features=self.plan.input_width,
            classes=classes,
            task_type="binary" if classes == 2 else "multiclass" if classes else "regression",
        )

    def admit(self, limits: CausalLimits | None = None) -> dict[str, int]:
        effective = (
            self.limits if limits is None else recursive_effective_limits(self.limits, limits)
        )
        try:
            forest = self.plan.admit(effective, self.raw_limits)
            features = self.features.admit(self.rows, self.plan.input_width, effective)
            parameters = forest["parameters"] + features["parameters"]
            working = (
                forest["estimated_working_bytes"]
                + features["estimated_working_bytes"]
                + self.rows * (16 * self.plan.input_width + 64 * self.plan.estimators)
            )
            if parameters > effective.parameters or working > effective.working_bytes:
                raise ValueError("combined direct forest and feature population exceeds limits")
            return {"parameters": parameters, "estimated_working_bytes": working}
        except ValueError as error:
            raise GenerationResourceError(str(error)) from error


@dataclass(frozen=True, slots=True)
class RealizedDirectForestRecipe:
    request: DirectForestRecipe
    population: MixedFeaturePopulation
    forest: SampledRecursiveForest
    seed: int
    task_id: int
    version: str = "direct-forest-task-realized-r0-v1"

    @property
    def task(self) -> LinearRecipe:
        return self.request.task

    def __post_init__(self) -> None:
        if (
            self.version != "direct-forest-task-realized-r0-v1"
            or type(self.request) is not DirectForestRecipe
            or type(self.population) is not MixedFeaturePopulation
            or type(self.forest) is not SampledRecursiveForest
        ):
            raise ValueError("invalid realized direct forest task")
        self.request.admit()
        if (
            not exact_frozen_equal(self.request.plan, self.forest.plan)
            or not exact_frozen_equal(self.request.features, self.population.plan)
            or (self.population.rows, self.population.features)
            != (self.request.rows, self.request.plan.input_width)
            or not exact_frozen_equal(self.request.limits, self.forest.limits)
            or not exact_frozen_equal(self.request.raw_limits, self.forest.raw_limits)
        ):
            raise ValueError("direct forest records differ from request")
        for role, initial in (
            ("features", self.population.initial_rng),
            ("forest", self.forest.initial),
        ):
            if initial != snapshot_generator(direct_forest_stream(self.seed, self.task_id, role)):
                raise ValueError("direct forest records differ from source identity")
        self.population.__post_init__()
        self.forest.validate_replay(limits=self.request.limits)


def realize_direct_forest(
    request: DirectForestRecipe, *, seed: int, task_id: int
) -> RealizedDirectForestRecipe:
    request.admit()
    population = sample_mixed_features(
        request.features,
        rows=request.rows,
        features=request.plan.input_width,
        rng=direct_forest_stream(seed, task_id, "features"),
        limits=request.limits,
    )
    forest = sample_recursive_forest(
        request.plan,
        rng=direct_forest_stream(seed, task_id, "forest"),
        limits=request.limits,
        raw_limits=request.raw_limits,
    )
    return RealizedDirectForestRecipe(request, population, forest, seed, task_id)

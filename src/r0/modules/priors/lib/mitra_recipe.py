"""Addressable Mitra fit/predict requests and source-bound retained populations."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_population_fit import fit_population_tree
from r0.modules.priors.lib.fitted_population_plan import (
    FIT128,
    FP32_FIT128,
    FP32_POPULATION,
    MixedFitPopulation,
    PopulationTreePlan,
)
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.linear_versions import FP32_LINEAR
from r0.modules.priors.lib.mitra_compact import (
    COMPACT_REALIZED,
    COMPACT_REQUEST,
    CompactMitraPopulation,
    admit_compact,
    fingerprint,
)
from r0.modules.priors.lib.mitra_population import (
    MitraPredictionPopulation,
    admit_mitra_population,
    generate_mitra_population,
)
from r0.modules.priors.lib.population_forest_sampling import PopulationForestSamplingPlan
from r0.modules.priors.lib.representatives import record_fingerprint


def mitra_stream(seed: int, task_id: int, role: str) -> np.random.Generator:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("Mitra identities require exact nonnegative integers below 2**63")
    return np.random.default_rng(
        int(record_fingerprint(("mitra-r0-streams-v1", seed, task_id, role)), 16)
    )


@dataclass(frozen=True, slots=True)
class MitraRecipe:
    plan: PopulationTreePlan = PopulationTreePlan()
    mixed: MixedFitPopulation = MixedFitPopulation()
    rows: int = 64
    context_rows: int = 48
    split: int = 0
    limits: CausalLimits = CausalLimits()
    version: str = "mitra-task-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version not in ("mitra-task-request-r0-v1", COMPACT_REQUEST)
            or type(self.plan) not in (PopulationTreePlan, PopulationForestSamplingPlan)
            or (self.version == COMPACT_REQUEST) != self.plan.compact
            or type(self.mixed) is not MixedFitPopulation
            or type(self.limits) is not CausalLimits
            or self.plan.output_width != 1
            or any(type(v) is not int for v in (self.rows, self.context_rows, self.split))
            or not 16 <= self.rows <= (60000 if self.version == COMPACT_REQUEST else 20000)
            or not 1 <= self.context_rows < self.rows
            or not 0 <= self.split < 2**63
        ):
            raise ValueError("invalid Mitra task request")
        self.admit()
        self.task.__post_init__()

    @staticmethod
    def bind_precision(task: LinearRecipe, fields: dict[str, Any]) -> None:
        plan = fields.get("plan")
        if task.version == FP32_LINEAR and isinstance(plan, dict):
            values = cast(dict[str, Any], plan)
            if values.get("version") == "population-fitted-tree-plan-v1":
                values["version"] = FP32_POPULATION
            elif values.get("version") == FIT128:
                values["version"] = FP32_FIT128

    def admit(self, limits: CausalLimits | None = None) -> None:
        if limits is not None and type(limits) is not CausalLimits:
            raise ValueError("Mitra admission requires caller-owned CausalLimits")
        try:
            check = admit_compact if self.version == COMPACT_REQUEST else admit_mitra_population
            check(self.plan, self.rows, self.limits)
            if limits is not None:
                check(self.plan, self.rows, limits)
        except ValueError as error:
            raise GenerationResourceError(str(error)) from error

    @property
    def task(self) -> LinearRecipe:
        classes = self.plan.classes if self.plan.task == "classification" else 0
        version = "linear-v1"
        if self.version == COMPACT_REQUEST:
            if self.plan.input_width > 256:
                version = "linear-production-v2"
            elif self.rows > 20000:
                version = "linear-production-v1"
        return LinearRecipe(
            version=FP32_LINEAR if self.plan.fp32 else version,
            rows=self.rows,
            context_rows=self.context_rows,
            split=self.split,
            features=self.plan.input_width,
            signal_features=self.plan.input_width,
            active_features=self.plan.input_width,
            classes=classes,
            task_type="binary" if classes == 2 else "multiclass" if classes else "regression",
        )


@dataclass(frozen=True, slots=True)
class RealizedMitraRecipe:
    request: MitraRecipe
    population: MitraPredictionPopulation | CompactMitraPopulation
    seed: int
    task_id: int
    version: str = "mitra-task-realized-r0-v1"

    @property
    def task(self) -> LinearRecipe:
        return self.request.task

    def __post_init__(self) -> None:
        if type(self.request) is not MitraRecipe or (self.version, type(self.population)) != (
            (COMPACT_REALIZED, CompactMitraPopulation)
            if self.request.version == COMPACT_REQUEST
            else ("mitra-task-realized-r0-v1", MitraPredictionPopulation)
        ):
            raise ValueError("invalid realized Mitra task")
        self.request.admit()
        fit = self.population.fit
        if (
            not exact_frozen_equal(fit.plan, self.request.plan)
            or not exact_frozen_equal(fit.mixed, self.request.mixed)
            or self.population.rows != self.request.rows
        ):
            raise ValueError("Mitra population differs from requested plan")
        for role, initial in zip(
            ("fit-input", "fit-target", "backend", "prediction"),
            (*fit.initial_rng, self.population.initial_rng),
            strict=True,
        ):
            if initial != snapshot_generator(mitra_stream(self.seed, self.task_id, role)):
                raise ValueError("Mitra population differs from source identity")
        self.population.__post_init__()


def realize_mitra(request: MitraRecipe, *, seed: int, task_id: int) -> RealizedMitraRecipe:
    request.admit()
    if request.version == COMPACT_REQUEST:
        fit = fit_population_tree(
            request.plan,
            population="mixed-independent",
            mixed=request.mixed,
            input_rng=mitra_stream(seed, task_id, "fit-input"),
            target_rng=mitra_stream(seed, task_id, "fit-target"),
            backend_rng=mitra_stream(seed, task_id, "backend"),
            limits=request.limits,
        )
        initial = snapshot_generator(mitra_stream(seed, task_id, "prediction"))
        compact = CompactMitraPopulation(
            fit, request.rows, initial, fingerprint(fit, request.rows, initial)
        )
        return RealizedMitraRecipe(request, compact, seed, task_id, COMPACT_REALIZED)
    population = generate_mitra_population(
        request.plan,
        mixed=request.mixed,
        rows=request.rows,
        input_rng=mitra_stream(seed, task_id, "fit-input"),
        target_rng=mitra_stream(seed, task_id, "fit-target"),
        backend_rng=mitra_stream(seed, task_id, "backend"),
        prediction_rng=mitra_stream(seed, task_id, "prediction"),
        limits=request.limits,
    )
    return RealizedMitraRecipe(request, population, seed, task_id)

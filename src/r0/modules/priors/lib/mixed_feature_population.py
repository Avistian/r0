"""Standalone mixed-feature populations; no dummy targets, estimator or fitting rows."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_population_plan import MixedFitPopulation
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape

_DEFAULT_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class MixedFeaturePlan:
    categorical_fraction: tuple[float, float] = (0.0, 1.0)
    gaussian_mean: float = 0.0
    gaussian_scale: float = 1.0
    geometric_probability: float = 0.5
    maximum_cardinality: int = 100
    probabilities: str = "uniform"
    concentration: float = 1.0
    version: str = "mitra-mixed-feature-plan-r0-v1"

    @property
    def fp32(self) -> bool:
        return self.version == "mitra-mixed-feature-plan-fp32-v1"

    def __post_init__(self) -> None:
        if self.version != "mitra-mixed-feature-plan-r0-v1" and not self.fp32:
            raise ValueError("unsupported mixed feature plan")
        fields = asdict(self)
        del fields["version"]
        # Same feature laws as fitted Mitra, with no exposed unused target controls.
        MixedFitPopulation(**fields)

    def admit(self, rows: int, features: int, limits: CausalLimits) -> dict[str, int]:
        if (
            type(rows) is not int
            or not 1 <= rows <= 20000
            or type(features) is not int
            or not 1 <= features <= 256
            or type(limits) is not CausalLimits
        ):
            raise ValueError("invalid mixed feature population dimensions or limits")
        return limits.admit_dimensions(
            (features,),
            ((),),
            rows=rows,
            calibration_rows=rows,
            features=features,
            outputs=1,
            extra_parameters=8 * rows * features + 1000 * features + 2000,
            extra_working_channels=8 * features,
        )


def mixed_feature_draws(
    plan: MixedFeaturePlan,
    rows: int,
    features: int,
    rng: np.random.Generator,
    capture: RawDrawLedger | None,
) -> tuple[NDArray[np.float32 | np.float64], tuple[int, ...]]:
    dtype = np.float32 if plan.fp32 else np.float64

    def draw(
        role: str, law: str, shape: tuple[int, ...], parameters: tuple[tuple[str, Any], ...] = ()
    ) -> NDArray[Any]:
        return recorded_draw(
            rng,
            capture,
            owner=("mixed-features",),
            role=role,
            distribution=law + "-fp32" if plan.fp32 and law != "permutation" else law,
            shape=shape,
            parameters=parameters,
        )

    low, high = plan.categorical_fraction
    fraction = (
        low
        if low == high
        else float(draw("categorical-fraction", "uniform", (), (("low", low), ("high", high))))
    )
    count = math.floor(dtype(fraction) * (features + 1))
    if count > features:
        raise ValueError("categorical feature count exceeds width; no silent clipping")
    order = draw("categorical-indices", "permutation", (features,), (("count", features),))
    chosen = set(map(int, order[:count]))
    cardinalities = [0] * features
    x = np.empty((rows, features), dtype=dtype)
    for column in range(features):
        role = f"feature-{column}"
        if column not in chosen:
            x[:, column] = plan.gaussian_mean + plan.gaussian_scale * draw(role, "normal", (rows,))
            continue
        u = float(draw(f"cardinality-{column}", "random", ()))
        ratio = (
            0.0
            if plan.geometric_probability == 1
            else float(np.log1p(-np.float32(u)) / np.log1p(-np.float32(plan.geometric_probability)))
            if plan.fp32
            else math.log1p(-u) / math.log1p(-plan.geometric_probability)
        )
        if ratio >= plan.maximum_cardinality:
            raise ValueError("geometric category draw exceeds admitted cap; no retry or clipping")
        classes = 1 + math.floor(ratio)
        cardinalities[column] = classes
        weights = np.ones(classes, dtype=dtype)
        if plan.probabilities == "dirichlet-r0":
            weights = draw(
                role + "-mass", "gamma", (classes,), (("concentration", plan.concentration),)
            )
        if not np.isfinite(weights.sum()) or weights.sum() <= 0:
            raise ValueError("undefined categorical mass; no retry")
        probabilities = tuple(map(float, weights / weights.sum()))
        x[:, column] = draw(
            role, "choice", (rows,), (("count", classes), ("probabilities", probabilities))
        )
    if not np.isfinite(x).all():
        raise ValueError("nonfinite mixed feature population; no retry")
    return x, tuple(cardinalities)


@dataclass(frozen=True, slots=True)
class MixedFeaturePopulation:
    plan: MixedFeaturePlan
    rows: int
    features: int
    inputs: Matrix
    cardinalities: tuple[int, ...]
    initial_rng: GeneratorSnapshot
    final_rng: GeneratorSnapshot
    raw_draws: tuple[RawDrawRecord, ...]
    version: str = "mitra-mixed-feature-population-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "mitra-mixed-feature-population-r0-v1"
            or type(self.plan) is not MixedFeaturePlan
            or type(self.rows) is not int
            or not 1 <= self.rows <= 20000
            or type(self.features) is not int
            or not 1 <= self.features <= 256
            or matrix_shape(self.inputs) != (self.rows, self.features)
            or type(self.cardinalities) is not tuple
            or len(self.cardinalities) != self.features
            or any(
                type(c) is not int or not 0 <= c <= self.plan.maximum_cardinality
                for c in self.cardinalities
            )
            or type(self.initial_rng) is not GeneratorSnapshot
            or type(self.final_rng) is not GeneratorSnapshot
            or type(self.raw_draws) is not tuple
            or any(type(r) is not RawDrawRecord for r in self.raw_draws)
        ):
            raise ValueError("invalid standalone mixed feature population")
        rng = self.initial_rng.restore()
        ledger = RawDrawLedger()
        with ledger.transactions({"features": rng}) as (streams, capture):
            x, cardinalities = mixed_feature_draws(
                self.plan, self.rows, self.features, streams["features"], capture
            )
        if (
            frozen_matrix(x) != self.inputs
            or cardinalities != self.cardinalities
            or snapshot_generator(rng) != self.final_rng
            or ledger.freeze() != self.raw_draws
        ):
            raise ValueError("mixed feature population differs from retained draw custody")


def sample_mixed_features(
    plan: MixedFeaturePlan,
    *,
    rows: int,
    features: int,
    rng: np.random.Generator,
    limits: CausalLimits = _DEFAULT_LIMITS,
) -> MixedFeaturePopulation:
    if type(plan) is not MixedFeaturePlan:
        raise ValueError("mixed features require their explicit plan")
    plan.admit(rows, features, limits)
    ledger = RawDrawLedger()
    with ledger.transactions({"features": rng}) as (streams, capture):
        staged = streams["features"]
        initial = snapshot_generator(staged)
        x, cardinalities = mixed_feature_draws(plan, rows, features, staged, capture)
        result = MixedFeaturePopulation(
            plan,
            rows,
            features,
            frozen_matrix(x),
            cardinalities,
            initial,
            snapshot_generator(staged),
            capture.freeze(),
        )
        admit_function_metadata(asdict(result), limits)
        return result


def mixed_feature_population_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> MixedFeaturePopulation:
    admit_function_metadata(data, limits)
    raw = fitted_object(data, MixedFeaturePopulation)
    fields = fitted_object(raw.get("plan"), MixedFeaturePlan)
    fields["categorical_fraction"] = fitted_array(fields.get("categorical_fraction"), 2)
    plan = MixedFeaturePlan(**fields)
    rows, features = raw.get("rows"), raw.get("features")
    if type(rows) is not int or type(features) is not int:
        raise ValueError("mixed feature dimensions must be integers")
    plan.admit(rows, features, limits)
    raw["plan"] = plan
    raw["inputs"] = tuple(fitted_array(r, 256) for r in fitted_array(raw.get("inputs"), 20000))
    raw["cardinalities"] = fitted_array(raw.get("cardinalities"), 256)
    for key in ("initial_rng", "final_rng"):
        raw[key] = GeneratorSnapshot(**fitted_object(raw.get(key), GeneratorSnapshot))
    raw["raw_draws"] = tuple(
        decode_fitted_raw_draw(r) for r in fitted_array(raw.get("raw_draws"), 2048)
    )
    return MixedFeaturePopulation(**raw)

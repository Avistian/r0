"""Mitra fit/predict populations with explicit shared feature-law custody."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_population_decoding import population_fit_from_dict
from r0.modules.priors.lib.fitted_population_fit import PopulationTreeFit, fit_population_tree
from r0.modules.priors.lib.fitted_population_plan import MixedFitPopulation, PopulationTreePlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.population_forest_sampling import PopulationForestSamplingPlan
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord, numpy_draw
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape

_DEFAULT_LIMITS = CausalLimits()


def admit_mitra_population(plan: PopulationTreePlan, rows: int, limits: CausalLimits) -> None:
    if type(rows) is not int or not 1 <= rows <= 20000:
        raise ValueError("Mitra prediction population requires 1..20000 rows")
    plan.admit(limits)
    leaf_width = plan.classes if plan.task == "classification" and plan.family != "gbdt" else 1
    forest_parameters = plan.tree_bound * plan.nodes_per_tree_bound * (4 + leaf_width)
    limits.admit_dimensions(
        (plan.input_width, plan.output_width),
        ((), ()),
        rows=rows,
        calibration_rows=plan.rows,
        features=plan.input_width,
        outputs=plan.output_width,
        extra_parameters=forest_parameters
        + 8 * (rows + plan.rows) * (plan.input_width + plan.output_width)
        + 10000,
        extra_working_channels=8 * (plan.input_width + plan.output_width + plan.classes),
    )


def prediction_features(
    fit: PopulationTreeFit, rows: int, rng: np.random.Generator, capture: RawDrawLedger | None
) -> NDArray[np.float32 | np.float64]:
    mixed = fit.mixed
    if mixed is None or fit.population != "mixed-independent":
        raise ValueError("Mitra fresh features require a mixed-independent fit")
    # The fitting ledger binds the categorical probability vectors, including
    # Dirichlet draws. Fresh rows reuse these laws, not the old feature samples.
    choices = {
        r.role: r.parameters for r in fit.raw_draws if r.distribution in ("choice", "choice-fp32")
    }
    x = np.empty((rows, fit.plan.input_width), dtype=np.float32 if fit.plan.fp32 else np.float64)
    for column, cardinality in enumerate(fit.cardinalities):
        law = ("choice" if cardinality else "normal") + ("-fp32" if fit.plan.fp32 else "")
        params = choices[f"feature-{column}"] if cardinality else ()
        values = (
            numpy_draw(rng, law, (rows,), params)
            if capture is None
            else recorded_draw(
                rng,
                capture,
                owner=("mitra-prediction",),
                role=f"feature-{column}",
                distribution=law,
                shape=(rows,),
                parameters=params,
            )
        )
        x[:, column] = (
            values if cardinality else mixed.gaussian_mean + mixed.gaussian_scale * values
        )
    if not np.isfinite(x).all():
        raise ValueError("nonfinite Mitra fresh features; no retry")
    return x


@dataclass(frozen=True, slots=True)
class MitraPredictionPopulation:
    fit: PopulationTreeFit
    rows: int
    inputs: Matrix
    predictions: Matrix
    initial_rng: GeneratorSnapshot
    final_rng: GeneratorSnapshot
    raw_draws: tuple[RawDrawRecord, ...]
    feature_policy: str = "shared-fit-feature-laws-r0-v1"
    version: str = "mitra-predict-population-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "mitra-predict-population-r0-v1"
            or self.feature_policy != "shared-fit-feature-laws-r0-v1"
            or type(self.fit) is not PopulationTreeFit
            or self.fit.population != "mixed-independent"
            or type(self.rows) is not int
            or not 1 <= self.rows <= 20000
            or matrix_shape(self.inputs) != (self.rows, self.fit.plan.input_width)
            or matrix_shape(self.predictions) != (self.rows, self.fit.plan.output_width)
            or type(self.initial_rng) is not GeneratorSnapshot
            or type(self.final_rng) is not GeneratorSnapshot
            or type(self.raw_draws) is not tuple
            or any(type(r) is not RawDrawRecord for r in self.raw_draws)
        ):
            raise ValueError("invalid Mitra prediction population")
        rng = self.initial_rng.restore()
        ledger = RawDrawLedger()
        with ledger.transactions({"prediction": rng}) as (streams, capture):
            x = prediction_features(self.fit, self.rows, streams["prediction"], capture)
        predicted = evaluate_fitted_tree(self.fit.function, torch.as_tensor(x))
        if (
            frozen_matrix(x) != self.inputs
            or frozen_matrix(predicted.numpy()) != self.predictions
            or snapshot_generator(rng) != self.final_rng
            or ledger.freeze() != self.raw_draws
        ):
            raise ValueError("Mitra prediction population differs from retained draw custody")


def predict_mitra_population(
    fit: PopulationTreeFit,
    *,
    rows: int,
    rng: np.random.Generator,
    limits: CausalLimits = _DEFAULT_LIMITS,
) -> MitraPredictionPopulation:
    """Generate fresh features and hard predictions without fitting an estimator."""
    if type(fit) is not PopulationTreeFit or type(limits) is not CausalLimits:
        raise ValueError("Mitra predictions require a population fit and caller limits")
    admit_mitra_population(fit.plan, rows, limits)
    fit.__post_init__()
    ledger = RawDrawLedger()
    with ledger.transactions({"prediction": rng}) as (streams, capture):
        staged = streams["prediction"]
        initial = snapshot_generator(staged)
        x = prediction_features(fit, rows, staged, capture)
        y = evaluate_fitted_tree(fit.function, torch.as_tensor(x)).numpy()
        result = MitraPredictionPopulation(
            fit,
            rows,
            frozen_matrix(x),
            frozen_matrix(y),
            initial,
            snapshot_generator(staged),
            capture.freeze(),
        )
        admit_function_metadata(asdict(result), limits)
        return result


def generate_mitra_population(
    plan: PopulationTreePlan,
    *,
    mixed: MixedFitPopulation,
    rows: int,
    input_rng: np.random.Generator,
    target_rng: np.random.Generator,
    backend_rng: np.random.Generator,
    prediction_rng: np.random.Generator,
    limits: CausalLimits = _DEFAULT_LIMITS,
) -> MitraPredictionPopulation:
    """Algorithm-2-shaped fit then predict, atomic across all four RNG streams.

    Backend settings and shared fitting/prediction feature laws are explicit r0
    choices where the paper does not fully specify parameter or lifecycle laws.
    """
    if (
        type(plan) not in (PopulationTreePlan, PopulationForestSamplingPlan)
        or type(limits) is not CausalLimits
    ):
        raise ValueError("Mitra generation requires its fitting plan and caller limits")
    admit_mitra_population(plan, rows, limits)
    with raw_transactions(
        {
            "input": input_rng,
            "target": target_rng,
            "backend": backend_rng,
            "prediction": prediction_rng,
        },
        None,
    ) as (streams, _):
        fit = fit_population_tree(
            plan,
            population="mixed-independent",
            mixed=mixed,
            input_rng=streams["input"],
            target_rng=streams["target"],
            backend_rng=streams["backend"],
            limits=limits,
        )
        return predict_mitra_population(fit, rows=rows, rng=streams["prediction"], limits=limits)


def mitra_population_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> MitraPredictionPopulation:
    """Bounded JSON reconstruction; replay does not import or refit sklearn."""
    admit_function_metadata(data, limits)
    raw = fitted_object(data, MitraPredictionPopulation)
    raw["fit"] = population_fit_from_dict(raw.get("fit"), limits=limits)
    rows = raw.get("rows")
    if type(rows) is not int:
        raise ValueError("Mitra prediction population requires an integer row count")
    admit_mitra_population(raw["fit"].plan, rows, limits)
    for key in ("inputs", "predictions"):
        raw[key] = tuple(fitted_array(row, 256) for row in fitted_array(raw.get(key), 20000))
    for key in ("initial_rng", "final_rng"):
        raw[key] = GeneratorSnapshot(**fitted_object(raw.get(key), GeneratorSnapshot))
    raw["raw_draws"] = tuple(
        decode_fitted_raw_draw(v) for v in fitted_array(raw.get("raw_draws"), 256)
    )
    return MitraPredictionPopulation(**raw)

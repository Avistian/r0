"""Shared-table backend adapter, retaining native XGBoost JSON for no-refit replay."""

import importlib
from dataclasses import asdict

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_validation import validate_backend_fit
from r0.modules.priors.lib.fitted_population_fit import admit_population_fit
from r0.modules.priors.lib.fitted_population_plan import PopulationTreePlan
from r0.modules.priors.lib.fitted_tree_backend import fit_backend
from r0.modules.priors.lib.fitted_tree_records import FrozenFittedTreeFunction
from r0.modules.priors.lib.population_forest_sampling import PopulationForestSamplingPlan
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.weight_geometry import Matrix
from r0.modules.priors.lib.xgboost_fitting import canonical_xgboost_record
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector
from r0.modules.priors.lib.xgboost_vector_export import export_xgboost_vector

type SharedFitPlan = PopulationTreePlan | PopulationXGBoostPlan
type SharedFitFunction = FrozenFittedTreeFunction | FrozenXGBoostVector


def plan_contract(plan: SharedFitPlan) -> tuple[int, int, str, int]:
    if isinstance(plan, PopulationXGBoostPlan):
        return (
            plan.input_width,
            plan.target_width,
            "regression" if plan.objective == "reg:squarederror" else "classification",
            plan.output_width if plan.objective == "multi:softprob" else 2,
        )
    if type(plan) not in (PopulationTreePlan, PopulationForestSamplingPlan):
        raise ValueError("unsupported shared fitting backend plan")
    return plan.input_width, plan.output_width, plan.task, plan.classes


def seed_width(plan: SharedFitPlan) -> int:
    return 1 if isinstance(plan, PopulationXGBoostPlan) else plan.output_width


def admit_shared_backend(plan: SharedFitPlan, limits: CausalLimits) -> int:
    if isinstance(plan, PopulationXGBoostPlan):
        cost = plan.admit(limits, RawDrawLimits())
        if (
            cost
            + 12 * plan.model_byte_bound
            + 256 * plan.rows * (plan.input_width + plan.target_width)
            > limits.working_bytes
        ):
            raise ValueError("shared XGBoost prospective workspace exceeds limit")
        return plan.retained_number_bound + (12 * plan.model_byte_bound + 127) // 128
    admit_population_fit(plan, limits)
    return plan.tree_bound * plan.nodes_per_tree_bound * (4 + plan.classes)


def fit_shared_backend(
    plan: SharedFitPlan,
    inputs: Matrix,
    targets: Matrix,
    seeds: tuple[int, ...],
    limits: CausalLimits,
) -> tuple[SharedFitFunction, tuple[str, ...], str, str]:
    x, y = np.asarray(inputs, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if not isinstance(plan, PopulationXGBoostPlan):
        outputs, parameters, version = fit_backend(plan, x, y, seeds)
        return FrozenFittedTreeFunction(plan.input_width, outputs), parameters, version, ""
    if (np.abs(x) > np.finfo(np.float32).max).any() or (np.abs(y) > np.finfo(np.float32).max).any():
        raise ValueError("shared XGBoost fit values exceed float32 support")
    backend = importlib.import_module("xgboost")
    if backend.__version__ != "3.4.1":
        raise ValueError("shared XGBoost requires CPU backend 3.4.1")
    parameters = plan.backend_parameters(seeds[0])
    model = backend.train(parameters, backend.DMatrix(x, label=y), num_boost_round=plan.estimators)
    raw = bytes(model.save_raw(raw_format="json"))
    if len(raw) > plan.model_byte_bound:
        raise ValueError("shared XGBoost native model exceeds admitted bound")
    function = export_xgboost_vector(raw, limits=limits)
    return (
        function,
        (canonical_xgboost_record(parameters),),
        backend.__version__,
        raw.decode("ascii"),
    )


def validate_shared_backend(
    plan: SharedFitPlan,
    function: SharedFitFunction,
    seeds: tuple[int, ...],
    parameters: tuple[str, ...],
    targets: Matrix,
    backend_version: str,
    model_json: str,
    limits: CausalLimits,
) -> None:
    if not isinstance(plan, PopulationXGBoostPlan):
        if type(function) is not FrozenFittedTreeFunction or model_json:
            raise ValueError("sklearn shared fit must retain its exported function")
        validate_backend_fit(plan, function, seeds, parameters, targets)
        return
    if (
        type(function) is not FrozenXGBoostVector
        or backend_version != "3.4.1"
        or type(model_json) is not str
        or not model_json.isascii()
        or not 1 <= len(model_json) <= plan.model_byte_bound
        or parameters != (canonical_xgboost_record(plan.backend_parameters(seeds[0])),)
    ):
        raise ValueError("shared XGBoost model or backend metadata differs")
    actual = export_xgboost_vector(model_json.encode("ascii"), limits=limits)
    if canonical_xgboost_record(asdict(actual)) != canonical_xgboost_record(asdict(function)):
        raise ValueError("shared XGBoost native model differs from exported function")
    if (actual.input_width, actual.output_width, actual.objective, len(actual.trees)) != (
        plan.input_width,
        plan.output_width,
        plan.objective,
        plan.estimators,
    ):
        raise ValueError("shared XGBoost model geometry differs from plan")
    for tree in actual.trees:
        depths = [0] * len(tree.features)
        for index, feature in enumerate(tree.features):
            if feature >= 0:
                depths[tree.left[index]] = depths[tree.right[index]] = depths[index] + 1
        if max(depths) > plan.depth:
            raise ValueError("shared XGBoost model exceeds declared depth")

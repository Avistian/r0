"""Deterministic declared backend settings, independent of sklearn imports/refits."""

from typing import Any

from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan
from r0.modules.priors.lib.forest_sampling_plan import ForestSamplingPlan
from r0.modules.priors.lib.population_forest_sampling import PopulationForestSamplingPlan


def fitted_backend_contract(plan: FittedTreePlan, seed: int) -> dict[str, Any]:
    classifier = plan.task == "classification"
    settings: dict[str, Any] = {
        "random_state": seed,
        "max_depth": plan.depth,
    }
    if plan.family != "gbdt":
        settings["criterion"] = "gini" if classifier else "squared_error"
    if plan.family == "dt":
        settings["splitter"] = plan.splitter
        if plan.version == "tabforest-sqrt-fitted-tree-plan-v1":
            settings["max_features"] = "sqrt"
    else:
        settings["n_estimators"] = plan.estimators
    if plan.family in ("rf", "extra_trees"):
        settings.update(
            n_jobs=1, bootstrap=plan.family == "rf", max_features="sqrt" if classifier else 1.0
        )
    if isinstance(plan, (ForestSamplingPlan, PopulationForestSamplingPlan)):
        settings.update(
            bootstrap=plan.bootstrap, max_samples=plan.max_samples, max_features=plan.max_features
        )
    if plan.family == "gbdt":
        settings.update(
            learning_rate=plan.learning_rate,
            loss="log_loss" if classifier else "squared_error",
            init=None,
        )
    return settings

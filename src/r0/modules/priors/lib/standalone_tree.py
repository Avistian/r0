"""Dispatch source-specific standalone tree task lifecycles."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.direct_forest_decoding import direct_forest_from_dict
from r0.modules.priors.lib.direct_forest_output import generate_direct_forest
from r0.modules.priors.lib.direct_forest_recipe import (
    DirectForestRecipe,
    RealizedDirectForestRecipe,
)
from r0.modules.priors.lib.mitra_decoding import mitra_from_dict
from r0.modules.priors.lib.mitra_output import generate_mitra
from r0.modules.priors.lib.mitra_recipe import MitraRecipe, RealizedMitraRecipe
from r0.modules.priors.lib.probability_forest_output import generate_probability_forest
from r0.modules.priors.lib.probability_forest_recipe import (
    ProbabilityForestRecipe,
    probability_forest_from_dict,
)
from r0.modules.priors.lib.tabforest_decoding import tabforest_from_dict
from r0.modules.priors.lib.tabforest_output import generate_tabforest
from r0.modules.priors.lib.tabforest_realization import RealizedTabForestRecipe
from r0.modules.priors.lib.tabforest_recipe import TabForestRecipe
from r0.modules.priors.lib.training_task import TrainingTask

STANDALONE_TREES = (
    ProbabilityForestRecipe,
    DirectForestRecipe,
    RealizedDirectForestRecipe,
    MitraRecipe,
    RealizedMitraRecipe,
    TabForestRecipe,
    RealizedTabForestRecipe,
)
type StandaloneTree = (
    ProbabilityForestRecipe
    | DirectForestRecipe
    | RealizedDirectForestRecipe
    | MitraRecipe
    | RealizedMitraRecipe
    | TabForestRecipe
    | RealizedTabForestRecipe
)


def standalone_tree_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> StandaloneTree | None:
    version = data.get("version")
    if version == "probability-forest-request-r0-v1":
        return probability_forest_from_dict(data, limits=limits)
    if version in ("direct-forest-task-request-r0-v1", "direct-forest-task-realized-r0-v1"):
        return direct_forest_from_dict(data, limits=limits)
    if version in (
        "mitra-task-request-r0-v1",
        "mitra-task-realized-r0-v1",
        "mitra-fit128-request-r0-v1",
        "mitra-fit128-realized-r0-v1",
    ):
        return mitra_from_dict(data, limits=limits)
    if version in ("tabforest-batch-request-r0-v1", "tabforest-batch-realized-r0-v1"):
        return tabforest_from_dict(data, limits=limits)
    return None


def generate_standalone_tree(
    recipe: StandaloneTree, *, seed: int, task_id: int, device: str
) -> TrainingTask:
    if isinstance(recipe, ProbabilityForestRecipe):
        return generate_probability_forest(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, (DirectForestRecipe, RealizedDirectForestRecipe)):
        return generate_direct_forest(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, (MitraRecipe, RealizedMitraRecipe)):
        return generate_mitra(recipe, seed=seed, task_id=task_id, device=device)
    return generate_tabforest(recipe, seed=seed, task_id=task_id, device=device)

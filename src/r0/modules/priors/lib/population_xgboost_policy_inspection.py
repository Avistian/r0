"""Query-row policy trace and distinctly scoped retained fitting tables."""

from collections.abc import Sequence

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.population_task_semantics import population_task_record
from r0.modules.priors.lib.population_xgboost_policy_output import (
    validate_population_xgboost_policy_task,
)
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_output import generate_typed_policy_task
from r0.modules.priors.lib.xgboost_population_inspection import explain_xgboost_population
from r0.modules.priors.lib.xgboost_population_output import generate_xgboost_population_graph


def explain_population_xgboost_policy(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
):
    from r0.modules.priors.lib.generation_graph import explain_generation

    cap = limits or CausalLimits()
    recipe = validate_population_xgboost_policy_task(task, limits=cap)
    raw = population_task_record(task)
    inner = generate_typed_policy_task(recipe.policy, seed=raw["seed"], task_id=raw["task_id"])
    trace = explain_generation(
        inner, indices, component=component, column_start=column_start, limits=cap
    )
    original = generate_xgboost_population_graph(
        recipe.source, seed=raw["seed"], task_id=raw["task_id"]
    )
    fits = explain_xgboost_population(
        original, indices, component=component, column_start=column_start, limits=cap
    )
    trace["nodes"].extend(
        n for n in fits["nodes"] if n.get("parameters", {}).get("scope") == "fit-population"
    )
    return {
        **trace,
        "kind": "sampled_population_xgboost_policy",
        "episode_id": task.episode_id,
        "population": recipe.source.population,
        "query_refit": False,
    }

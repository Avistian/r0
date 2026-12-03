"""Original, immediate-parent and current query traces retain separate fitting rows."""

from collections.abc import Sequence
from dataclasses import replace

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.intervention_chain_output import generate_intervention_chain
from r0.modules.priors.lib.population_task_semantics import population_task_record
from r0.modules.priors.lib.population_xgboost_chain_output import (
    generate_population_xgboost_chain,
    validate_population_xgboost_chain_task,
)
from r0.modules.priors.lib.population_xgboost_chain_records import ordinary_chain
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.xgboost_population_inspection import explain_xgboost_population
from r0.modules.priors.lib.xgboost_population_output import generate_xgboost_population_graph


def explain_population_xgboost_chain(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
):
    from r0.modules.priors.lib.generation_graph import explain_generation

    cap = limits or CausalLimits()
    chain = validate_population_xgboost_chain_task(task, limits=cap)
    record = population_task_record(task)
    identity = {"seed": record["seed"], "task_id": record["task_id"]}
    inner = generate_intervention_chain(ordinary_chain(chain), **identity)
    trace = explain_generation(
        inner, indices, component=component, column_start=column_start, limits=cap
    )
    original = generate_xgboost_population_graph(chain.source, **identity)
    parent = (
        original
        if len(chain.steps) == 1
        else generate_population_xgboost_chain(replace(chain, steps=chain.steps[:-1]), **identity)
    )
    fits = explain_xgboost_population(
        original, indices, component=component, column_start=column_start, limits=cap
    )
    trace["nodes"].extend(
        n for n in fits["nodes"] if n.get("parameters", {}).get("scope") == "fit-population"
    )
    trace["chain"].update(
        {
            "chain_id": chain.identity,
            "parent_id": chain.steps[-1].parent_id,
            "origin_episode_id": original.episode_id,
            "parent_episode_id": parent.episode_id,
            "current_episode_id": task.episode_id,
            "fit_seed": chain.source.fit_seed,
            "fit_task_id": chain.source.fit_task_id,
            "scope": (
                "Original query row order, fixed fitted functions, cumulative execution hooks; "
                "fit rows separately scoped."
            ),
        }
    )
    return {
        **trace,
        "kind": "population_xgboost_intervention_chain",
        "episode_id": task.episode_id,
        "population": chain.source.population,
        "query_refit": False,
    }

"""Original/parent/current GP traces retain actual roots and independent target fits."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from r0.modules.priors.lib.causal_intervention_inspection import retained_intervention_steps
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_chain_decoding import gp_chain_from_dict
from r0.modules.priors.lib.gp_chain_output import generate_gp_chain_with_trace
from r0.modules.priors.lib.intervention_policy_validation import validate_policy_task
from r0.modules.priors.lib.training_task import TrainingTask


def gp_chain_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    nodes: list[dict[str, Any]],
    *,
    column_start: int,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generate import generate_task
    from r0.modules.priors.lib.generation_graph import explain_generation

    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("GP chain inspection does not support observation wrappers")
    record = json.loads(task.recipe_json)
    chain = gp_chain_from_dict(record["recipe"], limits=limits or CausalLimits())
    last_step = chain.steps[-1]
    identity = {"seed": record["seed"], "task_id": record["task_id"]}
    replay, execution, runtime = generate_gp_chain_with_trace(chain, **identity)
    validate_policy_task(task, replay)

    def scoped(scope: str) -> Callable[..., None]:
        def emit(key: str, label: str, parents: list[str], *args: Any) -> None:
            add(
                f"{scope}:{key}",
                f"{scope.title()}: {label}",
                [f"{scope}:{p}" for p in parents],
                *args,
            )

        return emit

    current = retained_intervention_steps(
        task, indices, scoped("current"), recipe=runtime, execution=execution
    )
    del replay, execution, runtime
    origin = generate_task(chain.source, **identity)
    graph = explain_generation(origin, indices, column_start=column_start, limits=limits)
    for scope in ("origin", "parent") if len(chain.steps) == 1 else ("origin",):
        for node in graph["nodes"]:
            nodes.append(
                {
                    **node,
                    "id": f"{scope}:{node['id']}",
                    "label": f"{scope.title()}: {node['label']}",
                    "parents": [f"{scope}:{p}" for p in node["parents"]],
                }
            )
    parent_episode = origin.episode_id
    parent_population = chain.original.source.population_id
    if len(chain.steps) > 1:
        parent, execution, runtime = generate_gp_chain_with_trace(
            replace(chain, steps=chain.steps[:-1]), **identity
        )
        parent_episode = parent.episode_id
        parent_population = chain.steps[-2].population.population_id
        retained_intervention_steps(
            parent, indices, scoped("parent"), recipe=runtime, execution=execution
        )
    order = {"origin": 0, "parent": 1, "current": 2}
    nodes.sort(key=lambda node: order[node["id"].split(":", 1)[0]])
    return {
        "version": "generation-graph-v1",
        "kind": "gp_intervention_chain",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component_count": 0,
        "component": None,
        "chain": {
            "chain_id": chain.identity,
            "parent_id": last_step.parent_id,
            "basis": last_step.basis,
            "steps": len(chain.steps),
            "origin_episode_id": origin.episode_id,
            "parent_episode_id": parent_episode,
            "current_episode_id": task.episode_id,
            "origin_population_id": chain.original.source.population_id,
            "parent_population_id": parent_population,
            "current_population_id": last_step.population.population_id,
            "scope": (
                "Actual retained GP roots, cumulative execution and original "
                "target calibration; no query fit."
            ),
            "current_execution": current.get("intervention"),
        },
    }

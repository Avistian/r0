"""Origin, immediate parent and current traces from the actual cumulative hooks."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from r0.modules.priors.lib.causal_intervention_inspection import retained_intervention_steps
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.intervention_chain_decoding import intervention_chain_from_dict
from r0.modules.priors.lib.intervention_chain_output import generate_chain_with_trace
from r0.modules.priors.lib.intervention_policy_validation import validate_policy_task
from r0.modules.priors.lib.training_task import TrainingTask


def chain_steps(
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
        raise ValueError("intervention chain inspection does not support observation wrappers")
    record = json.loads(task.recipe_json)
    chain = intervention_chain_from_dict(record["recipe"], limits=limits or CausalLimits())
    identity = {"seed": record["seed"], "task_id": record["task_id"]}
    replay, execution, runtime = generate_chain_with_trace(chain, **identity)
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
    original = generate_task(chain.origin, **identity)
    graph = explain_generation(original, indices, column_start=column_start, limits=limits)
    origin_nodes = graph["nodes"]
    for node in origin_nodes:
        nodes.append(
            {
                **node,
                "id": f"origin:{node['id']}",
                "label": f"Origin: {node['label']}",
                "parents": [f"origin:{p}" for p in node["parents"]],
            }
        )
    if len(chain.steps) == 1:
        for node in origin_nodes:
            nodes.append(
                {
                    **node,
                    "id": f"parent:{node['id']}",
                    "label": f"Parent: {node['label']}",
                    "parents": [f"parent:{p}" for p in node["parents"]],
                }
            )
        parent_episode = original.episode_id
        parent_metadata = {"same_as_origin": True}
    else:
        parent, execution, runtime = generate_chain_with_trace(
            replace(chain, steps=chain.steps[:-1]), **identity
        )
        parent_episode = parent.episode_id
        parent_metadata = retained_intervention_steps(
            parent, indices, scoped("parent"), recipe=runtime, execution=execution
        )
    order = {"origin": 0, "parent": 1, "current": 2}
    nodes.sort(key=lambda node: order[node["id"].split(":", 1)[0]])
    return {
        "version": "generation-graph-v1",
        "kind": "intervention_chain",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component_count": 0,
        "component": None,
        "chain": {
            "chain_id": chain.identity,
            "parent_id": chain.steps[-1].parent_id,
            "basis": chain.steps[-1].basis,
            "steps": len(chain.steps),
            "origin_episode_id": original.episode_id,
            "parent_episode_id": parent_episode,
            "current_episode_id": task.episode_id,
            "precedence": "Later writes replace matching locations; equation edits retain clamps.",
            "scope": "Original rows and original target calibration; cumulative execution hooks.",
            "current_execution": current.get("intervention"),
            "parent_execution": parent_metadata.get("intervention"),
        },
    }

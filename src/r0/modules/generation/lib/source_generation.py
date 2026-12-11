"""Generate a source before the outer observation and failure boundaries."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from r0.modules.generation.lib.expected_plan import capture_expected_plan
from r0.modules.generation.lib.recipe_sampling_record import sampling_record
from r0.modules.priors import CausalLimits, TrainingTask

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def generate_source(request: "RunRequest", task_id: int) -> TrainingTask:
    from r0.modules.generation.lib.requests import generate_task, selected_recipe

    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "per-task"
    ):
        from r0.modules.generation.lib.task_construction import resolve_task_construction

        effective, receipt = resolve_task_construction(
            request.construction, episode_seed=request.seed, task_id=task_id
        )
        task = generate_source(replace(request, construction=effective), task_id)
        record = json.loads(task.recipe_json)
        record["construction_sampling"] = receipt
        return replace(
            task,
            recipe_json=json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )
    if request.construction is not None and json.loads(request.construction.controls_json).get(
        "topology"
    ) in ("tree-extension", "tree-ensemble"):
        from r0.modules.generation.lib.tree_extension_construction import generate_tree_extension

        return generate_tree_extension(
            request.construction,
            limits=request.causal_limits or CausalLimits(),
            seed=request.seed,
            task_id=task_id,
            device=request.device,
        )
    selected = selected_recipe(request, task_id)
    capture_expected_plan(request, task_id, selected)
    task = generate_task(selected, seed=request.seed, task_id=task_id, device=request.device)
    sampling = sampling_record(request)
    if sampling is None:
        return task
    record = json.loads(task.recipe_json)
    record["sampling"] = sampling
    return replace(
        task, recipe_json=json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

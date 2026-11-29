"""Inspect retained I2 geometry episodes after full mutation/custody validation."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.functional_steps import functional_steps
from r0.modules.priors.lib.i2_geometry_output import generate_i2_geometry, i2_geometry_from_dict
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.target_inspection import target_steps
from r0.modules.priors.lib.training_task import TrainingTask


def i2_geometry_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("I2 geometry transport fields differ")
    recipe = i2_geometry_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_i2_geometry(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    runtime_record = {
        **record,
        "recipe": asdict(recipe.runtime),
        "execution": {**record["execution"], "implementation": recipe.runtime.version},
    }
    card = json.loads(expected.mechanism_json)["geometry"]
    signal = functional_steps(runtime_record, card, indices, add, limits=limits)
    targets = target_steps(
        asdict(recipe.task),
        signal,
        indices,
        lambda role: functional_rng(record["seed"], record["task_id"], role),
        add,
    )
    rows = list(indices)
    add(
        "inputs",
        "Observed table features",
        [f"readout-{i}" for i, _ in recipe.runtime.observed],
        "declared observed channels from accepted graph",
        expected.inputs[rows],
        {"observed": recipe.runtime.observed},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "i2_proposed_geometry",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "proposal_count": len(recipe.proposals.proposals),
        "signal_max_error": float((signal - expected.scores[rows]).abs().max()),
        "target_max_error": float((targets - expected.targets[rows]).abs().max()),
    }

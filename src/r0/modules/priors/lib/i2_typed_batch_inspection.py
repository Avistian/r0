"""Inspect custody-checked original rows of typed I2 actual populations."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.i2_typed_batch_decoding import i2_typed_batch_from_dict
from r0.modules.priors.lib.i2_typed_batch_output import generate_i2_typed_batch
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def i2_typed_batch_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("typed I2 batch transport fields differ")
    recipe = i2_typed_batch_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_i2_typed_batch(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    assert recipe.first is not None
    nodes = recipe.continuation.latest.nodes if recipe.continuation else recipe.first.nodes
    categories = (
        recipe.continuation.latest.categories if recipe.continuation else recipe.first.categories
    )
    rows = list(indices)
    for i, node in enumerate(nodes):
        add(
            f"state-{i}",
            f"Retained propagated state {i}",
            [],
            "actual typed population equation",
            torch.tensor(node.state, dtype=torch.float64)[rows],
            {},
        )
        add(
            f"readout-{i}",
            f"Retained numerical readout {i}",
            [],
            "captured numerical channels",
            torch.tensor(node.readout, dtype=torch.float64)[rows],
            {},
        )
    for category in categories:
        add(
            f"category-{category.variable}",
            f"Captured category {category.variable}",
            [],
            "category capture before structural noise and node importance",
            torch.tensor(category.categories, dtype=torch.int64)[rows, None],
            {"probabilities": [list(category.probabilities[row]) for row in rows]},
        )
    add(
        "inputs",
        "Observed typed variables",
        [],
        "declared typed readouts",
        expected.inputs[rows],
        {},
    )
    add(
        "target",
        "Native captured target",
        [],
        "declared target capture",
        expected.targets[rows, None],
        {},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "i2_typed_actual_batch",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "proposal_count": len(recipe.proposals.proposals),
        "target_origin": "native-variable-v1",
        "target_max_error": float(
            (task.targets[rows].to(torch.float64) - expected.targets[rows].to(torch.float64))
            .abs()
            .max()
        ),
    }

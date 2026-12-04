"""Original-row traces from custody-checked retained I2 populations."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.i2_batch_output import generate_i2_batch, i2_batch_from_dict
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.target_inspection import target_steps
from r0.modules.priors.lib.training_task import TrainingTask


def i2_batch_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("I2 batch transport fields differ")
    recipe = i2_batch_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_i2_batch(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    assert recipe.first is not None
    nodes = recipe.continuation.latest.nodes if recipe.continuation else recipe.first.nodes
    rows = list(indices)
    for i, node in enumerate(nodes):
        add(
            f"state-{i}",
            f"Retained node {i} propagated state",
            [],
            "frozen actual-population equation",
            torch.tensor(node.state, dtype=torch.float64)[rows],
            {"pass": len(recipe.request.later_rows)},
        )
        add(
            f"readout-{i}",
            f"Retained node {i} captured readout",
            [],
            "retained capture before structural innovation",
            torch.tensor(node.readout, dtype=torch.float64)[rows],
            {},
        )
    signal = torch.tensor(recipe.scores, dtype=torch.float64)[rows]
    add(
        "signal",
        "Retained target score",
        [f"readout-{n}" for n, _ in recipe.first.request.target],
        "declared target channels",
        signal,
        {},
    )
    targets = target_steps(
        asdict(recipe.task),
        signal,
        indices,
        lambda role: functional_rng(recipe.seed, recipe.task_id, "i2-actual-batch-task-v1", role),
        add,
    )
    add(
        "inputs",
        "Observed retained inputs",
        [f"readout-{n}" for n, _ in recipe.first.request.observed],
        "declared observed channels",
        expected.inputs[rows],
        {},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "i2_actual_batch",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "proposal_count": len(recipe.proposals.proposals),
        "signal_max_error": float((signal - expected.scores[rows]).abs().max()),
        "target_max_error": float((targets - expected.targets[rows]).abs().max()),
    }

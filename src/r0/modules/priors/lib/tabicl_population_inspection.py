"""Inspect original rows only after validating complete table-bound MLP replay."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.functional_steps import functional_steps
from r0.modules.priors.lib.tabicl_population_output import (
    generate_tabicl_population_network,
    tabicl_population_network_from_dict,
)
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.target_inspection import target_steps
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_population_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("TabICL population transport fields differ")
    recipe = tabicl_population_network_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_population_network(
        recipe, seed=record["seed"], task_id=record["task_id"]
    )
    validate_tabicl_task(task, expected, recipe.version)
    rows = list(indices)
    context = recipe.context()
    add(
        "tabicl-root-population",
        "Retained first-table root rows",
        [],
        "source root draws normalized on this original table",
        torch.tensor(recipe.values, dtype=torch.float64)[rows],
        {"population_id": context.population_id, "normalization": asdict(recipe.batch)},
    )

    def bound_add(
        key: str,
        label: str,
        parents: list[str],
        formula: str,
        values: torch.Tensor,
        parameters: dict[str, Any],
    ):
        if key in ("root-0", "function-0") and not parents:
            parents = ["tabicl-root-population"]
            formula = "retained normalized root population; no replacement root draw"
            parameters = context.metadata(0)
        add(key, label, parents, formula, values, parameters)

    runtime_record = {
        **record,
        "recipe": asdict(recipe.base),
        "execution": {**record["execution"], "implementation": recipe.base.version},
    }
    card = json.loads(expected.mechanism_json)["runtime"]
    signal = functional_steps(
        runtime_record, card, indices, bound_add, limits=limits, root_populations=context
    )
    targets = target_steps(
        asdict(recipe.task),
        signal,
        indices,
        lambda role: functional_rng(recipe.seed, recipe.task_id, role),
        bound_add,
    )
    add(
        "inputs",
        "Observed table features",
        [f"readout-{i}" for i, _ in recipe.base.observed],
        "declared observed channels",
        expected.inputs[rows],
        {"observed": recipe.base.observed},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "tabicl_population_network",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "signal_max_error": float((signal - expected.scores[rows]).abs().max()),
        "target_max_error": float((targets - expected.targets[rows]).abs().max()),
    }

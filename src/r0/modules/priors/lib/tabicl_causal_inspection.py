"""Inspect causal networks only after complete source and emitted-table validation."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_steps import functional_steps
from r0.modules.priors.lib.tabicl_causal_output import (
    generate_tabicl_causal_mlp,
    tabicl_causal_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_causal_mlp_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("causal MLP transport fields differ")
    recipe = tabicl_causal_mlp_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_causal_mlp(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    rows = list(indices)
    context = recipe.context()
    add(
        "tabicl-root-population",
        "Actual normalized root rows",
        [],
        "complete-table source normalization",
        torch.tensor(recipe.realization.values, dtype=torch.float64)[rows],
        {"normalization": asdict(recipe.realization.batch)},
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
            formula = "retained actual roots; no replacement draw"
            parameters = context.metadata(0)
        add(key, label, parents, formula, values, parameters)

    runtime = recipe.realization.base
    runtime_record = {
        **record,
        "recipe": asdict(runtime),
        "execution": {**record["execution"], "implementation": runtime.version},
    }
    signal = functional_steps(
        runtime_record,
        json.loads(expected.mechanism_json)["runtime"],
        indices,
        bound_add,
        limits=limits,
        root_populations=context,
    )
    add(
        "inputs",
        "Converted features",
        list(dict.fromkeys(f"readout-{i}" for i, _ in runtime.observed)),
        "source categorical conversion, normalization and padding",
        expected.inputs[rows],
        {"options": asdict(recipe.realization.conversion.options)},
    )
    add(
        "target",
        "Converted scalar target",
        ["signal"],
        "complete-table source conversion",
        expected.targets[rows],
        {"raw_roles": tuple(d.role for d in recipe.realization.conversion.raw)},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "tabicl_causal_mlp",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "signal_max_error": float((signal - expected.scores[rows]).abs().max()),
        "target_max_error": float((expected.targets[rows] - task.targets[rows].cpu()).abs().max()),
    }

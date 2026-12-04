"""Bounded replay checks and retained row weights for synthetic environment inspection."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.reweighted_environment import (
    generate_reweighted_environment,
    reweighted_environment_from_dict,
)
from r0.modules.priors.lib.training_task import TrainingTask


def environment_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    recipe = reweighted_environment_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_reweighted_environment(
        recipe, seed=record["seed"], task_id=record["task_id"]
    )
    if (
        json.loads(task.mechanism_json) != json.loads(expected.mechanism_json)
        or any(
            not torch.equal(getattr(task, key).cpu(), getattr(expected, key))
            for key in ("inputs", "targets", "scores", "context_indices", "query_indices")
        )
        or task.probabilities is not None
        or task.classes != expected.classes
        or task.task_type != expected.task_type
        or task.feature_schema != expected.feature_schema
        or task.source_task_id != expected.source_task_id
        or task.episode_id != expected.episode_id
    ):
        raise ValueError("environment record or selected rows differ from replay")
    card = json.loads(expected.mechanism_json)
    receipt = card["environment_weights"]
    rows = [card["selected_rows"][i] for i in indices]
    weights = torch.tensor([receipt["weights"][i] for i in rows], dtype=torch.float64)
    add(
        "environment-weight",
        "Selected pool row weights",
        [],
        "empirical exponential row law calibrated to declared KL",
        weights,
        {"pool_rows": rows, "tau": receipt["tau"], "actual_kl": receipt["actual_kl"]},
    )
    add(
        "inputs",
        "Selected environment inputs",
        ["environment-weight"],
        "copy source pool rows with replacement",
        expected.inputs[list(indices)],
        {},
    )
    add(
        "signal",
        "Underlying source scores",
        ["environment-weight"],
        "source scores; not the reweighted conditional posterior",
        expected.scores[list(indices)],
        {},
    )
    add(
        "target",
        "Selected environment targets",
        ["environment-weight"],
        "copy generated source labels; no post-selection target renormalization",
        expected.targets[list(indices)],
        {},
    )
    return {
        "version": "generation-graph-v1",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component": None,
        "component_count": 0,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
        "environment_kl": receipt["actual_kl"],
        "pool_row_indices": rows,
        "sampling": "with-replacement",
        "fit_scope": card["fit_scope"],
    }


def assembly_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.environment_assembly import (
        environment_assembly_from_dict,
        generate_environment_assembly,
    )

    record = json.loads(task.recipe_json)
    recipe = environment_assembly_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_environment_assembly(recipe, seed=record["seed"], task_id=record["task_id"])
    if (
        json.loads(task.mechanism_json) != json.loads(expected.mechanism_json)
        or any(
            not torch.equal(getattr(task, key).cpu(), getattr(expected, key))
            for key in ("inputs", "targets", "scores", "context_indices", "query_indices")
        )
        or task.probabilities is not None
        or task.classes != expected.classes
        or task.task_type != expected.task_type
        or task.feature_schema != expected.feature_schema
        or task.source_task_id != expected.source_task_id
        or task.episode_id != expected.episode_id
    ):
        raise ValueError("environment assembly record or selected rows differ from replay")
    card = json.loads(expected.mechanism_json)
    ids = torch.tensor([card["row_sources"][i][0] for i in indices], dtype=torch.float64)
    add(
        "environment-id",
        "Diagnostic environment identity",
        [],
        "privileged provenance; not a predictor feature",
        ids,
        {
            "environment_seeds": card["environment_seeds"],
            "support_counts": card["support_counts"],
            "query_counts": card["query_counts"],
        },
    )
    for key, title in (
        ("inputs", "Assembled inputs"),
        ("scores", "Underlying member scores"),
        ("targets", "Assembled targets"),
    ):
        add(
            key,
            title,
            ["environment-id"],
            "copy selected rows without changing values",
            getattr(expected, key)[list(indices)],
            {},
        )
    return {
        "version": "generation-graph-v1",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component": None,
        "component_count": 0,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
        "environment_count": len(recipe.environments) + 1,
        "support_counts": card["support_counts"],
        "query_counts": card["query_counts"],
    }

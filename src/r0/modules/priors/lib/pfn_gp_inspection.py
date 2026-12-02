"""Bounded row views of an identity-replayed raw PFN GP draw."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.pfn_gp_hyperprior import generate_pfn_gp, pfn_gp_from_dict
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.training_task import TrainingTask


def pfn_gp_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = population_task_record(task)
    recipe = pfn_gp_from_dict(record["recipe"], limits or CausalLimits())
    expected = generate_pfn_gp(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, expected, record)
    selected = list(indices)
    card = json.loads(expected.mechanism_json)
    add(
        "inputs",
        "Caller-declared GP locations",
        [],
        "X ~ declared input law",
        expected.inputs[selected],
        {},
    )
    add(
        "signal",
        "Raw zero-mean GP",
        ["inputs"],
        "f = sqrt(K) z",
        expected.scores[selected],
        {
            "hyperparameters": card["hyperparameters"],
            "raw_hyperparameter_draws": card["raw_hyperparameter_draws"],
            "dependency_rows": list(range(recipe.task.rows)),
            "normalization": "none",
        },
    )
    add(
        "targets",
        "Noisy GP observations",
        ["signal"],
        "y = f + noise_standard_deviation * epsilon",
        expected.targets[selected, None],
        {
            "noise_augmentation": card["noise_augmentation"],
            "noise_standard_deviation": card["noise_standard_deviation"],
        },
    )
    return {
        "kind": "pfn_gp_gamma",
        "prior": recipe.prior,
        "rows": selected,
        "source_task_id": expected.source_task_id,
    }

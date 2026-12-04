"""Retained P1 interval and permutation inspection with public keyed replay."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.paper_class_boundaries import (
    generate_paper_boundaries,
    paper_boundaries_from_dict,
)
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.training_task import TrainingTask


def paper_boundary_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = population_task_record(task)
    recipe = paper_boundaries_from_dict(record["recipe"], limits or CausalLimits())
    expected = generate_paper_boundaries(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, expected, record)
    card = json.loads(expected.mechanism_json)
    selected = list(indices)
    add(
        "continuous-target",
        "Original continuous target",
        [],
        "source target before class conversion",
        torch.tensor(card["continuous_targets"], dtype=torch.float64)[selected, None],
        {},
    )
    add(
        "targets",
        "Sampled intervals and label permutation",
        ["continuous-target"],
        "permutation[sum(boundary < continuous target)]",
        expected.targets[selected, None],
        card["fit"],
    )
    return {
        "kind": "p1-class-boundaries",
        "rows": selected,
        "probabilities_semantics": "not supplied; realized labels are not posterior probabilities",
    }

"""Emit scalar source tables with their complete subgroup construction envelope."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_population_output import emit_validated_tabicl_population
from r0.modules.priors.lib.tabicl_scalar_mlp import TabICLScalarMLP
from r0.modules.priors.lib.training_task import TrainingTask


def generate_tabicl_scalar_mlp(
    recipe: TabICLScalarMLP, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    recipe.validate_custody()
    return emit_validated_tabicl_scalar(recipe, seed=seed, task_id=task_id, device=device)


def emit_validated_tabicl_scalar(
    recipe: TabICLScalarMLP, *, seed: int, task_id: int, device: str
) -> TrainingTask:
    """Internal emission after source custody was validated in this operation."""
    task = emit_validated_tabicl_population(
        recipe.population, seed=seed, task_id=task_id, device=device
    )
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    card = {
        "version": recipe.version,
        "family": "tabicl_subgroup_scalar_mlp",
        "group_id": recipe.subgroup.group.group_id,
        "subgroup_id": recipe.subgroup.subgroup_id,
        "qualification": (
            "scalar source before Reg2Cls; NumPy construction differs from Torch draws"
        ),
        "population": json.loads(task.mechanism_json),
    }
    source_id = record_fingerprint((config, seed, task_id))
    return replace(
        task,
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )

"""Saved matched pairs bind all original fitting custody and current row identities."""

from dataclasses import asdict

import torch

from r0.modules.priors.lib.batch_graph_task import validate_batch_graph_task
from r0.modules.priors.lib.batch_intervention_output import (
    generate_batch_intervention,
    validate_batch_intervention_task,
)
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.pairs import TaskPair
from r0.modules.priors.lib.population_task_semantics import population_task_record
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_batch_task import validate_typed_batch_task


def generate_batch_intervention_pair(recipe: BatchGraphIntervention, *, seed: int, task_id: int):
    from r0.modules.priors.lib.generate import generate_task

    before = generate_task(recipe.source, seed=seed, task_id=task_id)
    after = generate_batch_intervention(recipe, seed=seed, task_id=task_id)
    return TaskPair(
        before, after, encode(compare_batch_intervention_pair(before, after, limits=recipe.limits))
    )


def compare_batch_intervention_pair(
    before: TrainingTask, after: TrainingTask, *, limits: CausalLimits | None = None
):
    cap = limits or CausalLimits()
    recipe = validate_batch_intervention_task(after, limits=cap)
    b, a = population_task_record(before), population_task_record(after)
    validate = (
        validate_typed_batch_task
        if b["recipe"]["version"] == "actual-typed-batch-graph-recipe-v1"
        else validate_batch_graph_task
    )
    source = validate(before, limits=cap)
    if (
        encode(asdict(source)) != encode(asdict(recipe.source))
        or any(b[k] != a[k] for k in ("seed", "task_id"))
        or before.missing_mask is not None
        or before.observation_truth is not None
    ):
        raise ValueError("batch pair requires its exact original source and row identity")
    return {
        "version": "matched-batch-intervention-pair-v1",
        "mode": "matched",
        "before_episode": before.episode_id,
        "after_episode": after.episode_id,
        "base_mechanism_identity": record_fingerprint(asdict(source)),
        "query_refit": False,
        "original_rows": list(source.batch.row_ids),
        "original_fits_retained": True,
        "shared_root_rows": True,
        "shared_structural_noise": True,
        "shared_category_uniforms": True,
        "original_calibration_retained": True,
        "equal_inputs": torch.equal(before.inputs, after.inputs),
        "equal_targets": torch.equal(before.targets, after.targets),
    }

"""A retained batch population becomes exactly one identity-bound training dataset."""

from dataclasses import asdict, dataclass
from typing import Any

import torch

from r0.modules.priors.lib.batch_graph_pass import BatchGraphPass
from r0.modules.priors.lib.batch_graph_pass_decoding import batch_graph_pass_from_dict
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.task_output import complete_task
from r0.modules.priors.lib.training_task import TrainingTask

_LIMITS = CausalLimits()
_VERSION = "actual-batch-graph-recipe-v1"


@dataclass(frozen=True, slots=True)
class BatchGraphRecipe:
    batch: BatchGraphPass
    seed: int
    task_id: int
    version: str = _VERSION

    def __post_init__(self) -> None:
        if self.version != _VERSION or type(self.batch) is not BatchGraphPass:
            raise ValueError("batch recipe requires its version and retained graph pass")
        preflight_batch_generation(asdict_identity(self), seed=self.seed, task_id=self.task_id)

    @property
    def task(self) -> LinearRecipe:
        return self.batch.request.task

    @property
    def limits(self) -> CausalLimits:
        return self.batch.request.limits


def asdict_identity(recipe: BatchGraphRecipe) -> dict[str, Any]:
    return {"version": recipe.version, "seed": recipe.seed, "task_id": recipe.task_id}


def preflight_batch_generation(
    data: dict[str, Any], *, seed: Any, task_id: Any, count: Any = 1, device: Any = "cpu"
) -> None:
    if (
        data.get("version")
        not in (_VERSION, "actual-typed-batch-graph-recipe-v1", "warmup-batch-graph-recipe-v1")
        or any(
            type(v) is not int or not 0 <= v < 2**63
            for v in (seed, task_id, data.get("seed"), data.get("task_id"))
        )
        or type(count) is not int
        or count != 1
        or device != "cpu"
        or (seed, task_id) != (data["seed"], data["task_id"])
    ):
        raise ValueError("batch generation requires its exact seed/task identity, count=1 and CPU")


def batch_graph_recipe_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchGraphRecipe:
    admit_function_metadata(data, limits)
    fields = functional_record(data, BatchGraphRecipe)
    preflight_batch_generation(fields, seed=fields.get("seed"), task_id=fields.get("task_id"))
    return BatchGraphRecipe(
        batch_graph_pass_from_dict(fields["batch"], limits=limits),
        fields["seed"],
        fields["task_id"],
        fields["version"],
    )


def generate_batch_graph_task(
    recipe: BatchGraphRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    preflight_batch_generation(asdict_identity(recipe), seed=seed, task_id=task_id, device=device)
    recipe.batch.validate_replay()
    card = {
        "family": "batch_graph",
        "version": recipe.version,
        "lifecycle": "fit-and-emit-one-actual-population-v1",
        "calibration": "same actual ancestral rows as emitted graph population",
        "target_adapter": "shared-regression-classification-adapter-v1",
        "row_ids": recipe.batch.row_ids,
        "capture_stage": "before structural innovation and node importance",
        "source_fidelity": "numerical-first-pass-reference-not-complete-upstream-prior",
        "seed": seed,
        "task_id": task_id,
    }
    return complete_task(
        recipe.task,
        asdict(recipe),
        card,
        torch.tensor(recipe.batch.inputs, dtype=torch.float64),
        torch.tensor(recipe.batch.scores, dtype=torch.float64),
        seed=seed,
        task_id=task_id,
        rng=lambda *keys: functional_rng(seed, task_id, "batch-graph-task-v1", *keys),
    )


def validate_batch_graph_task(
    task: TrainingTask, *, limits: CausalLimits = _LIMITS
) -> BatchGraphRecipe:
    record = population_task_record(task)
    preflight_batch_generation(
        record["recipe"],
        seed=record["seed"],
        task_id=record["task_id"],
        device=record["execution"]["device"],
    )
    recipe = batch_graph_recipe_from_dict(record["recipe"], limits=limits)
    replay = generate_batch_graph_task(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, replay, record)
    return recipe

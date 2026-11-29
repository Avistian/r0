"""Identity-bound typed batch datasets retain native captured labels and schema."""

import platform
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.batch_graph_task import preflight_batch_generation
from r0.modules.priors.lib.batch_typed_decoding import typed_batch_graph_pass_from_dict
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_evaluation import converted_rng
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask

_LIMITS = CausalLimits()
_VERSION = "actual-typed-batch-graph-recipe-v1"


@dataclass(frozen=True, slots=True)
class TypedBatchGraphRecipe:
    batch: TypedBatchGraphPass
    seed: int
    task_id: int
    version: str = _VERSION

    def __post_init__(self) -> None:
        if self.version != _VERSION or type(self.batch) is not TypedBatchGraphPass:
            raise ValueError("typed batch recipe requires its retained graph and version")
        preflight_batch_generation(self.identity(), seed=self.seed, task_id=self.task_id)

    def identity(self) -> dict[str, Any]:
        return {"version": self.version, "seed": self.seed, "task_id": self.task_id}

    @property
    def task(self) -> LinearRecipe:
        return self.batch.request.task()

    @property
    def limits(self) -> CausalLimits:
        return self.batch.request.limits


def typed_batch_recipe_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> TypedBatchGraphRecipe:
    admit_function_metadata(data, limits)
    try:
        fields = functional_record(data, TypedBatchGraphRecipe)
        preflight_batch_generation(fields, seed=fields.get("seed"), task_id=fields.get("task_id"))
        return TypedBatchGraphRecipe(
            typed_batch_graph_pass_from_dict(fields["batch"], limits=limits),
            fields["seed"],
            fields["task_id"],
            fields["version"],
        )
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed typed batch recipe") from error


def generate_typed_batch_task(
    recipe: TypedBatchGraphRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    preflight_batch_generation(recipe.identity(), seed=seed, task_id=task_id, device=device)
    recipe.batch.validate_replay()
    batch, task = recipe.batch, recipe.task
    config = asdict(recipe)
    source_id = record_fingerprint((config, seed, task_id))
    category = next(
        (c for c in batch.categories if c.variable == len(batch.request.vocabularies)), None
    )
    targets = torch.tensor(batch.targets, dtype=torch.int64 if category else torch.float64)
    permutation = torch.tensor(
        converted_rng(seed, task_id, "split", task.split).permutation(task.rows)
    )
    schema = tuple(
        TrainingFeature("binary" if len(v) == 2 else "categorical", v) if v else TrainingFeature()
        for v in batch.request.vocabularies
    )
    return TrainingTask(
        source_id,
        record_fingerprint((source_id, task.split, task.context_rows)),
        task.task_type,
        encode(
            {
                "recipe": config,
                "seed": seed,
                "task_id": task_id,
                "execution": {
                    "implementation": recipe.version,
                    "device": "cpu",
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "torch": str(torch.__version__),
                    "cpu_threads": torch.get_num_threads(),
                    "cuda": torch.version.cuda,
                    "gpu": None,
                },
            }
        ),
        encode(
            {
                "family": "typed_batch_graph",
                "version": recipe.version,
                "target_origin": "native-variable-v1",
                "capture_stage": "before structural innovation and node importance",
                "lifecycle": "fit-and-emit-one-actual-population-v1",
                "row_ids": batch.row_ids,
                "source_fidelity": "typed-first-pass-reference-not-complete-upstream-prior",
            }
        ),
        torch.tensor(batch.inputs, dtype=torch.float64),
        targets,
        torch.tensor(category.scores, dtype=torch.float64) if category else targets[:, None],
        torch.tensor(category.probabilities, dtype=torch.float64) if category else None,
        permutation[: task.context_rows],
        permutation[task.context_rows :],
        batch.request.target_vocabulary,
        schema,
        "native-variable-v1",
    )


def validate_typed_batch_task(
    task: TrainingTask, *, limits: CausalLimits = _LIMITS
) -> TypedBatchGraphRecipe:
    record = population_task_record(task)
    preflight_batch_generation(
        record["recipe"],
        seed=record["seed"],
        task_id=record["task_id"],
        device=record["execution"]["device"],
    )
    recipe = typed_batch_recipe_from_dict(record["recipe"], limits=limits)
    replay = generate_typed_batch_task(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, replay, record)
    return recipe

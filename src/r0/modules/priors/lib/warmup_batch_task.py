"""Discard one first-fit population and emit its fresh, identity-bound second pass."""

import platform
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.batch_continuation import BatchGraphContinuation
from r0.modules.priors.lib.batch_continuation_decoding import batch_continuation_from_dict
from r0.modules.priors.lib.batch_graph_pass import BatchGraphPass
from r0.modules.priors.lib.batch_graph_task import BatchGraphRecipe, preflight_batch_generation
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_evaluation import converted_rng
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.task_output import complete_task
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe

_LIMITS = CausalLimits()
_VERSION = "warmup-batch-graph-recipe-v1"


@dataclass(frozen=True, slots=True)
class WarmupBatchRecipe:
    continuation: BatchGraphContinuation
    seed: int
    task_id: int
    version: str = _VERSION

    def __post_init__(self) -> None:
        if self.version != _VERSION or type(self.continuation) is not BatchGraphContinuation:
            raise ValueError("warmup recipe requires its retained continuation and version")
        if len(self.continuation.passes) != 1 or self.continuation.latest.rows != self.task.rows:
            raise ValueError(
                "ensure_iid warmup requires one discarded fit pass and equal emitted rows"
            )
        preflight_batch_generation(self.identity(), seed=self.seed, task_id=self.task_id)

    def identity(self) -> dict[str, Any]:
        return {"version": self.version, "seed": self.seed, "task_id": self.task_id}

    @property
    def task(self) -> LinearRecipe:
        first = self.continuation.first
        return first.request.task if isinstance(first, BatchGraphPass) else first.request.task()

    @property
    def limits(self) -> CausalLimits:
        return self.continuation.first.request.limits


def warmup_batch_recipe_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> WarmupBatchRecipe:
    admit_function_metadata(data, limits)
    try:
        fields = functional_record(data, WarmupBatchRecipe)
        preflight_batch_generation(fields, seed=fields.get("seed"), task_id=fields.get("task_id"))
        return WarmupBatchRecipe(
            batch_continuation_from_dict(fields["continuation"], limits=limits),
            fields["seed"],
            fields["task_id"],
            fields["version"],
        )
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed warmup batch recipe") from error


def generate_warmup_batch_task(
    recipe: WarmupBatchRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    preflight_batch_generation(recipe.identity(), seed=seed, task_id=task_id, device=device)
    continuation, task = recipe.continuation, recipe.task
    continuation.validate_replay()
    first = continuation.first
    config = asdict(recipe)
    card = {
        "family": "warmup_batch_graph",
        "version": recipe.version,
        "ensure_iid": True,
        "warmup_passes": 1,
        "emitted_pass": 1,
        "independent_source_count": 1,
        "capture_stage": "before structural innovation and node importance",
        "source_fidelity": "warmup-lifecycle-reference-not-complete-upstream-prior",
    }
    inputs = torch.tensor(continuation.inputs, dtype=torch.float64)
    if isinstance(first, BatchGraphPass):
        output = complete_task(
            task,
            config,
            card,
            inputs,
            torch.tensor(continuation.scores, dtype=torch.float64),
            seed=seed,
            task_id=task_id,
            rng=lambda *keys: functional_rng(seed, task_id, "warmup-batch-task-v1", *keys),
            source_config=asdict(BatchGraphRecipe(first, seed, task_id)),
        )
        return replace(
            output,
            episode_id=record_fingerprint(
                (output.source_task_id, "warmup-pass-1", task.split, task.context_rows)
            ),
        )
    return _native_warmup(recipe, first, inputs, config, card)


def _native_warmup(
    recipe: WarmupBatchRecipe,
    first: TypedBatchGraphPass,
    inputs: torch.Tensor,
    config: dict[str, Any],
    card: dict[str, Any],
) -> TrainingTask:
    task, continuation = recipe.task, recipe.continuation
    seed, task_id = recipe.seed, recipe.task_id
    source_id = record_fingerprint(
        (asdict(TypedBatchGraphRecipe(first, seed, task_id)), seed, task_id)
    )
    category = next(
        (
            c
            for c in continuation.latest.categories
            if c.variable == len(first.request.vocabularies)
        ),
        None,
    )
    targets = torch.tensor(continuation.targets, dtype=torch.int64 if category else torch.float64)
    permutation = torch.tensor(
        converted_rng(seed, task_id, "warmup-split", task.split).permutation(task.rows)
    )
    schema = tuple(
        TrainingFeature("binary" if len(v) == 2 else "categorical", v) if v else TrainingFeature()
        for v in first.request.vocabularies
    )
    return TrainingTask(
        source_id,
        record_fingerprint((source_id, "warmup-pass-1", task.split, task.context_rows)),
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
        encode({**card, "target_origin": "native-variable-v1"}),
        inputs,
        targets,
        torch.tensor(continuation.scores, dtype=torch.float64),
        torch.tensor(category.probabilities, dtype=torch.float64) if category else None,
        permutation[: task.context_rows],
        permutation[task.context_rows :],
        first.request.target_vocabulary,
        schema,
        "native-variable-v1",
    )


def validate_warmup_batch_task(
    task: TrainingTask, *, limits: CausalLimits = _LIMITS
) -> WarmupBatchRecipe:
    record = population_task_record(task)
    preflight_batch_generation(
        record["recipe"],
        seed=record["seed"],
        task_id=record["task_id"],
        device=record["execution"]["device"],
    )
    recipe = warmup_batch_recipe_from_dict(record["recipe"], limits=limits)
    replay = generate_warmup_batch_task(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, replay, record)
    return recipe

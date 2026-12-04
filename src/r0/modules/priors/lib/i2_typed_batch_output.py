"""Identity-bound typed I2 actual populations retain captured targets and posteriors."""

import platform
from dataclasses import asdict

import numpy as np
import torch

from r0.modules.priors.lib.converted_evaluation import converted_rng
from r0.modules.priors.lib.i2_typed_batch_geometry import SampledI2TypedBatch
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def generate_i2_typed_batch(
    recipe: SampledI2TypedBatch, *, seed: int, task_id: int, device: str = "cpu"
):
    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id) != (recipe.seed, recipe.task_id)
    ):
        raise ValueError("typed I2 batch emission requires exact seed/task identity and CPU")
    recipe.validate_custody()
    if recipe.first is None:
        from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError

        raise I2ProposalExhaustedError(recipe, seed=seed, task_id=task_id)
    first, continued, task = recipe.first, recipe.continuation, recipe.task
    categories = continued.latest.categories if continued else first.categories
    category = next((c for c in categories if c.variable == len(first.request.vocabularies)), None)
    targets = torch.tensor(
        continued.targets if continued else first.targets,
        dtype=torch.int64 if category else torch.float64,
    )
    inputs = torch.tensor(continued.inputs if continued else first.inputs, dtype=torch.float64)
    scores = torch.tensor(category.scores, dtype=torch.float64) if category else targets[:, None]
    probabilities = torch.tensor(category.probabilities, dtype=torch.float64) if category else None
    config = asdict(recipe)
    source = record_fingerprint((config, seed, task_id))
    permutation = torch.tensor(
        converted_rng(seed, task_id, "i2-typed-batch-split", task.split).permutation(task.rows)
    )
    schema = tuple(
        TrainingFeature("binary" if len(v) == 2 else "categorical", v) if v else TrainingFeature()
        for v in first.request.vocabularies
    )
    return TrainingTask(
        source,
        record_fingerprint((source, task.split, task.context_rows)),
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
                "family": "i2_typed_actual_batch",
                "version": recipe.version,
                "target_origin": "native-variable-v1",
                "proposal_count": len(recipe.proposals.proposals),
                "later_rows": recipe.request.later_rows,
                "capture_stage": "before structural noise and node importance",
                "qualification": (
                    "Accepted I2 scope plus actual typed populations; "
                    "authored calibration/continuation laws, not complete source/checkpoint prior"
                ),
            }
        ),
        inputs,
        targets,
        scores,
        probabilities,
        permutation[: task.context_rows],
        permutation[task.context_rows :],
        first.request.target_vocabulary,
        schema,
        "native-variable-v1",
    )

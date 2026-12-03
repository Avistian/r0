"""Exact retained-batch replay shares the bounded saved-generation worker."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from r0.modules.explorer.lib.construction import caller_limits
from r0.modules.explorer.lib.saved import run_saved_document
from r0.modules.priors import TrainingTask


def admit_plain_batch(task: TrainingTask):
    record = json.loads(task.recipe_json)
    if (
        set(record) != {"recipe", "seed", "task_id", "execution"}
        or task.observation_truth is not None
        or task.missing_mask is not None
    ):
        raise ValueError("observed or wrapped batch archives require their complete outer workflow")
    return record


def replay_batch(output_dir: Path, task: TrainingTask, data: dict[str, Any]):
    record = admit_plain_batch(task)
    if record["recipe"].get("version") not in (
        "actual-batch-graph-recipe-v1",
        "actual-typed-batch-graph-recipe-v1",
        "matched-batch-graph-intervention-v1",
        "sampled-batch-intervention-policy-v1",
    ):
        raise ValueError("batch replay requires a retained batch archive")
    return run_saved_document(
        output_dir,
        {
            "recipe": record["recipe"],
            "seed": record["seed"],
            "start": record["task_id"],
            "count": 1,
            "group_size": 1,
            "device": data.get("device", "cpu"),
            "causal_limits": asdict(caller_limits(data)),
            "max_seconds": data.get("max_seconds", 60),
            "max_bytes": data.get("max_bytes", 256 * 1024**2),
        },
    )

"""Replay a complete ordered observation receipt before adopting its dataset."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from r0.modules.explorer.lib.construction import caller_limits
from r0.modules.explorer.lib.saved import run_saved_document
from r0.modules.priors import TrainingTask, record_fingerprint


def run_observed_record(
    output_dir: Path, record: dict[str, Any], data: dict[str, Any]
) -> tuple[TrainingTask, str, dict[str, Any]]:
    observation = record["observation"]
    if type(observation) is not dict:
        raise ValueError("this observation receipt requires opening its saved archive")
    observation = cast(dict[str, Any], observation)
    if observation.get("version") != "r0-observation-sequence-v1":
        raise ValueError("this observation receipt requires opening its saved archive")
    if observation.get("latent_provenance") is not None:
        raise ValueError("latent observation receipt requires its saved archive and row driver")
    if any(key in data for key in ("frozen_identity", "population_identity", "sampling")):
        raise ValueError("observation receipt replay cannot change source identity or sampling")
    if "sampling" in record or "source_sampling" in record:
        raise ValueError("sampled observation receipt requires its saved archive")
    request: dict[str, Any] = {
        "recipe": record["recipe"],
        "seed": record["seed"],
        "start": record["task_id"],
        "count": 1,
        "group_size": 1,
        "device": data.get("device", record.get("execution", {}).get("device", "cpu")),
        "max_seconds": data.get("max_seconds", 60),
        "max_bytes": data.get("max_bytes", 256 * 1024**2),
        "observation": {
            "version": "ordered-observation-request-v1",
            "sequence": observation["sequence"],
            "seed": observation["seed"],
        },
    }
    if "causal_limits" in data:
        request["causal_limits"] = asdict(caller_limits(data))
    result = run_saved_document(output_dir, request)
    if record_fingerprint(json.loads(result[0].recipe_json)) != record_fingerprint(record):
        raise ValueError(
            "regenerated observation receipt differs from the complete original record"
        )
    return result

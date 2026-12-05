"""Task-addressed categorical source choices, independent of mechanism RNG streams."""

import json
import re
from dataclasses import replace
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.training_task import TrainingTask

_VERSION = "categorical-source-selection-r0-v1"
MAX_SOURCE_COMPONENTS = 256


def source_selection(
    weights: tuple[tuple[str, int], ...],
    *,
    policy_id: str,
    construction_seed: int,
    seed: int,
    task_id: int,
) -> dict[str, Any]:
    if (
        type(weights) is not tuple
        or not 1 <= len(weights) <= MAX_SOURCE_COMPONENTS
        or any(
            type(e) is not tuple
            or len(e) != 2
            or type(e[0]) is not str
            or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", e[0]) is None
            or type(e[1]) is not int
            or not 0 <= e[1] <= 10**9
            for e in weights
        )
        or len({k for k, _ in weights}) != len(weights)
        or sum(v for _, v in weights) == 0
    ):
        raise ValueError("categorical source requires unique keys and nonnegative integer weights")
    if type(policy_id) is not str or re.fullmatch(r"[0-9a-f]{64}", policy_id) is None:
        raise ValueError("categorical source requires a policy digest")
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (construction_seed, seed, task_id)):
        raise ValueError("categorical source requires exact integer identities")
    ordered = sorted(weights)
    rng = np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                [
                    0x4F55544552,
                    construction_seed,
                    seed,
                    task_id,
                ]
            )
        )
    )
    ticket = int(rng.integers(sum(v for _, v in ordered)))
    stop = 0
    selected = ""
    for key, weight in ordered:
        stop += weight
        if ticket < stop:
            selected = key
            break
    return {
        "version": _VERSION,
        "policy_id": policy_id,
        "weights": ordered,
        "construction_seed": construction_seed,
        "seed": seed,
        "task_id": task_id,
        "ticket": ticket,
        "selected": selected,
        "numpy_version": np.__version__,
    }


def unwrap_source_selection(task: TrainingTask) -> TrainingTask:
    """Verify the draw; the generation manifest additionally binds component requests."""
    record = json.loads(task.recipe_json)
    if "outer_selection" not in record:
        return task
    receipt = record.pop("outer_selection")
    from r0.modules.priors.lib.m2_outer_contract import RECEIPT_VERSION, validate_m2_receipt

    if type(receipt) is not dict:
        raise ValueError("categorical source receipt fields differ")
    receipt = cast(dict[str, Any], receipt)
    if receipt.get("version") == RECEIPT_VERSION:
        receipt = validate_m2_receipt(receipt)
    if set(receipt) != {
        "version",
        "policy_id",
        "weights",
        "construction_seed",
        "seed",
        "task_id",
        "ticket",
        "selected",
        "numpy_version",
    }:
        raise ValueError("categorical source receipt fields differ")
    weights = receipt["weights"]
    if (
        type(weights) is not list
        or not 1 <= len(cast(list[Any], weights)) <= MAX_SOURCE_COMPONENTS
        or any(type(e) is not list or len(e) != 2 for e in cast(list[Any], weights))
    ):
        raise ValueError("categorical source weights must be bounded arrays")
    identity = record
    if "quality_retry" in record:
        quality = record["quality_retry"]
        if type(quality) is not dict or cast(dict[str, Any], quality).get("version") not in (
            "source-quality-retry-r0-v1",
            "source-quality-retry-r0-v2",
            "source-quality-retry-r0-v3",
        ):
            raise ValueError("categorical quality source identity is invalid")
        # Observed quality outputs retain the inner source seed for truth replay.
        # The quality wrapper owns the selector's episode identity; generation
        # separately validates its complete receipt against the effective request.
        identity = cast(dict[str, Any], quality)
    expected = source_selection(
        tuple((e[0], e[1]) for e in cast(list[Any], weights)),
        policy_id=receipt["policy_id"],
        construction_seed=receipt["construction_seed"],
        seed=identity["seed"],
        task_id=identity["task_id"],
    )
    if json.dumps(receipt, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("categorical source receipt differs from replay")
    return replace(task, recipe_json=json.dumps(record, sort_keys=True, separators=(",", ":")))

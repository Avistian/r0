"""Verify optional per-task seed custody before comparing original Gamma graph rows."""

import json
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.construction_identity import construction_identity
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.hyperprior_task_validation import validate_hyperprior_task
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.training_task import TrainingTask


def validate_gamma_task(
    task: TrainingTask, record: dict[str, Any], graph: GammaConvertedGraph, *, limits: CausalLimits
) -> None:
    if "construction_sampling" in record:
        receipt = record["construction_sampling"]
        if type(receipt) is not dict:
            raise ValueError("Gamma construction sampling receipt must be an object")
        receipt = cast(dict[str, Any], receipt)
        master, seed, task_id = (
            receipt.get("construction_seed"),
            record.get("seed"),
            record.get("task_id"),
        )
        if type(master) is not int or type(seed) is not int or type(task_id) is not int:
            raise ValueError("Gamma construction receipt requires integer identities")
        expected = construction_identity(
            {"topology": "gamma-converted", "request": asdict(graph.request)},
            construction_seed=master,
            episode_seed=seed,
            task_id=task_id,
        )
        if json.dumps(expected, sort_keys=True) != json.dumps(receipt, sort_keys=True):
            raise ValueError("Gamma per-task construction receipt differs")
        snapshots = tuple(
            snapshot_generator(np.random.default_rng(s))
            for s in np.random.SeedSequence(expected["derived_seed"]).spawn(5)
        )
        if snapshots != graph.initial:
            raise ValueError("Gamma per-task construction streams differ")
        record = {k: v for k, v in record.items() if k != "construction_sampling"}
        task = replace(task, recipe_json=encode(record))
    validate_hyperprior_task(task, record, limits=limits)

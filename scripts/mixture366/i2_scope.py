"""Measure request-local metadata reuse on the five previously profiled successful draws."""

import hashlib
import json
import time

import torch

from r0.modules.generation import TrainingMixture
from r0.modules.priors.lib.record_cost_scope import record_costs, scoped_record_costs


def run():
    torch.set_num_threads(1)
    for index in (0, 4, 6, 9, 15):
        recipe = TrainingMixture("reference", seed=366).proposal(index)
        reference = None
        for scoped in (False, True, True, False):
            raw = scoped_record_costs(recipe.raw) if scoped else recipe.raw
            wall = time.monotonic()
            cpu = time.process_time()
            task = raw()
            elapsed = time.process_time() - cpu
            duration = time.monotonic() - wall
            if record_costs.get() is not None:
                raise ValueError("metadata escaped request")
            if reference is None:
                reference = task
            for key in (
                "source_task_id",
                "episode_id",
                "task_type",
                "recipe_json",
                "mechanism_json",
                "classes",
                "feature_schema",
                "target_origin",
            ):
                if getattr(task, key) != getattr(reference, key):
                    raise ValueError(key)
            for key in (
                "inputs",
                "targets",
                "scores",
                "probabilities",
                "context_indices",
                "query_indices",
                "missing_mask",
            ):
                torch.testing.assert_close(
                    getattr(task, key), getattr(reference, key), rtol=0, atol=0, equal_nan=True
                )
            print(
                json.dumps(
                    dict(
                        index=index,
                        source=task.source_task_id,
                        recipe=hashlib.sha256(task.recipe_json.encode()).hexdigest(),
                        scoped=scoped,
                        wall=duration,
                        cpu=elapsed,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()

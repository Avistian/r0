"""A production linear child remains a direct recipe during composite recording."""

import json
from dataclasses import replace

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("rows", [16, 20_001])
def test_production_linear_composition_public_roundtrip(rows: int) -> None:
    controls = p.LinearRecipe(
        rows=rows,
        context_rows=rows // 2,
        features=2,
        signal_features=2,
        active_features=2,
        version="linear-production-v1",
    )
    recipe = p.CompositeRecipe(
        task=controls,
        components=(p.FunctionComponent(controls),),
        calibration_rows=256,
    )
    request = g.RunRequest(recipe, 27, 1, 120, 32 * 1024**2)
    task = g.generate_requested_task(request, 0).task
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = g.generate_requested_task(replace(request, recipe=restored), 0).task
    assert task.inputs.shape == (rows, 2)
    assert replay.recipe_json == task.recipe_json
    assert replay.source_task_id == task.source_task_id
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)

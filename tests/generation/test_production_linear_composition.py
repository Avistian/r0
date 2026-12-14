"""A production linear child remains a direct recipe during composite recording."""

import json
from dataclasses import replace

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("version", ["linear-production-v1", "linear-production-v2"])
@pytest.mark.parametrize("rows", [16, 20_001])
def test_production_linear_composition_public_roundtrip(rows: int, version: str) -> None:
    controls = p.LinearRecipe(
        rows=rows,
        context_rows=rows // 2,
        features=2,
        signal_features=2,
        active_features=2,
        version=version,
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


@pytest.mark.parametrize("rows", [25_000, 60_000])
def test_wide_linear_family_generates_and_replays_every_column(rows: int) -> None:
    request = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-production-v2"),
        shape=p.TabICLShapeOptions(
            version="tabicl-9530bd6-shape-large-rows-v1",
            min_features=512,
            max_features=512,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=g.production_family_components()["analytic/linear"]["mechanism"],
        seed=173,
        count=1,
    )
    item = g.generate_requested_task(request, 0)
    assert item.training_eligible
    task = item.task
    assert task.inputs.shape == (rows, 512)
    assert len(task.context_indices) == rows // 2
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(restored, p.LinearRecipe)
    assert restored.version == "linear-production-v2"
    replay = p.generate_linear(restored, seed=173, task_id=0)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    assert p.explain_generation(task, [0, rows - 1], column_start=480)["target_max_error"] < 1e-10

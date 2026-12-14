"""Public FP32 generation and independent mechanism replay."""

import json

import pytest
import torch

from r0.modules import priors as p
from r0.modules.episodes import TaskType


@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 5)])
def test_fp32_signal_and_targets_round_trip(kind: TaskType, classes: int) -> None:
    recipe = p.LinearRecipe(
        version="linear-fp32-v1",
        features=512,
        task_type=kind,
        classes=classes,
        noise_ratio=0.25 if not classes else 0,
    )
    task = p.generate_task(recipe, seed=367, task_id=5)
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    if classes:
        assert task.probabilities is not None
        assert task.probabilities.dtype == torch.float32
        assert task.targets.dtype == torch.long
    else:
        assert task.targets.dtype == torch.float32
    assert torch.equal(p.evaluate_signal(task, task.inputs), task.scores)
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=367, task_id=5)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)


def test_fp32_joint_gp_draw() -> None:
    recipe = p.GaussianProcessRecipe(
        task=p.LinearRecipe(version="linear-fp32-v1"), calibration_rows=64
    )
    first = p.generate_task(recipe, seed=367, task_id=0)
    assert first.inputs.dtype == first.targets.dtype == first.scores.dtype == torch.float32
    assert torch.equal(first.scores, p.generate_task(recipe, seed=367, task_id=0).scores)


def test_fp32_composition_keeps_shared_inputs_and_child_scores_in_profile() -> None:
    task = p.LinearRecipe(version="linear-fp32-v1")
    recipe = p.CompositeRecipe(components=(p.FunctionComponent(p.LinearRecipe()),), task=task)
    item = p.generate_task(recipe, seed=367, task_id=1)
    assert item.inputs.dtype == item.targets.dtype == item.scores.dtype == torch.float32
    child = json.loads(item.mechanism_json)["components"][0]["mechanism"]
    assert child["version"] == "linear-fp32-v1"
    assert torch.equal(p.evaluate_signal(item, item.inputs), item.scores)

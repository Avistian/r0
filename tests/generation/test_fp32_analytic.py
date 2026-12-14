"""Public FP32 analytic generation, calibration and exact replay."""

import json

import numpy as np
import pytest
import torch

from r0.modules import priors as p


@pytest.mark.parametrize("distribution", ["gaussian", "uniform", "student_t", "mixture"])
def test_grouped_fp32_replays_with_truncated_inputs(distribution: str) -> None:
    recipe = p.GroupedLinearRecipe(
        task=p.LinearRecipe(version="linear-fp32-v1"),
        inputs=p.InputDistribution(distribution=distribution, bound=1.5),
        calibration_rows=256,
    )
    task = p.generate_task(recipe, seed=367, task_id=5)
    assert task.inputs.dtype == task.scores.dtype == task.targets.dtype == torch.float32
    assert torch.all(task.inputs.abs() <= 1.5)
    card = json.loads(task.mechanism_json)
    for name in ("weights", "center", "scale"):
        assert np.asarray(card[name], dtype=np.float32).tolist() == card[name]
    assert torch.equal(p.evaluate_signal(task, task.inputs), task.scores)
    trace = p.explain_generation(task, [0, 3, 5])
    assert trace["target_max_error"] < 1e-5
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=367, task_id=5)
    assert torch.equal(replay.targets, task.targets)


_TASK = p.LinearRecipe(version="linear-fp32-v1", task_type="multiclass", classes=3)


@pytest.mark.parametrize(
    "recipe",
    [
        p.QuadraticRecipe(task=_TASK),
        p.PolynomialRecipe(task=_TASK),
        p.FourierRecipe(task=_TASK, family="rff", terms=8),
        p.FourierRecipe(task=_TASK, family="periodic", terms=8),
        p.SmoothRecipe(task=_TASK, family="radial"),
        p.SmoothRecipe(task=_TASK, family="sinusoidal", projection="ridge"),
    ],
)
def test_fp32_analytic_scores_and_calibration(
    recipe: p.QuadraticRecipe | p.PolynomialRecipe | p.FourierRecipe | p.SmoothRecipe,
) -> None:
    task = p.generate_task(recipe, seed=367, task_id=5)
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.probabilities is not None
    assert task.probabilities.dtype == torch.float32
    assert task.targets.dtype == torch.long
    card = json.loads(task.mechanism_json)
    fields = (
        "weights",
        "linear_weights",
        "center",
        "scale",
        "frequencies",
        "phases",
        "coefficients",
        "centers",
        "widths",
        "directions",
    )
    for name in fields:
        if name in card:
            assert np.asarray(card[name], dtype=np.float32).tolist() == card[name]
    assert torch.equal(p.evaluate_signal(task, task.inputs), task.scores)
    trace = p.explain_generation(task, [0, 3, 5])
    assert trace["target_max_error"] < 1e-5
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=367, task_id=5)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.scores, task.scores)
    assert torch.equal(replay.targets, task.targets)


def test_fp32_joint_gp_inspection_uses_saved_draw() -> None:
    recipe = p.GaussianProcessRecipe(
        task=p.LinearRecipe(version="linear-fp32-v1", noise_ratio=0.25), calibration_rows=32
    )
    task = p.generate_task(recipe, seed=367, task_id=5)
    trace = p.explain_generation(task, [0, 3, 5])
    assert trace["signal_max_error"] < 1e-5
    assert trace["target_max_error"] < 1e-5

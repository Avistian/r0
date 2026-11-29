"""Unobserved structural channels can vary targets while observed inputs stay fixed."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng


@pytest.mark.parametrize("width", [2, 4])
def test_hidden_root_channel_drives_target_without_added_noise(width: int):
    matrix = tuple(tuple(float(i == j and i != 0) for j in range(width)) for i in range(width))
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(matrix), p.JointRootBase("gaussian", width)
    )
    weights = tuple(3.0 if j == width - 1 else 0.0 for j in range(width))
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction((weights,)))
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (root, child),
        ((0, 0),),
        ((1, 0),),
    )
    restored = p.recipe_from_dict(asdict(recipe))
    task = p.generate_task(restored, seed=13, task_id=8)
    gaussian = functional_rng(13, 8, "root-base", 0).normal(size=(16, width))
    np.testing.assert_allclose(task.scores[:, 0].numpy(), 3 * gaussian[:, -1], rtol=1e-14)
    assert torch.equal(task.inputs, torch.zeros((16, 1), dtype=torch.float64))
    assert torch.var(task.scores) > 0
    other = p.generate_task(recipe, seed=14, task_id=8)
    assert torch.equal(task.inputs, other.inputs)
    assert not torch.equal(task.scores, other.scores)
    cut = replace(
        recipe, nodes=(root, replace(child, function=p.FrozenLinearFunction(((0.0,) * width,))))
    )
    cut_task = p.generate_task(cut, seed=13, task_id=8)
    assert torch.equal(cut_task.scores, torch.zeros_like(cut_task.scores))
    assert p.explain_generation(task, [15, 0, 15])["rows"] == [15, 0, 15]

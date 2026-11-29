"""Literal Xavier normal/uniform laws, including rectangular and auxiliary affines."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("law", ["xavier-normal", "xavier-uniform"])
@pytest.mark.parametrize(
    "family",
    ["dense", "gated", "skip", "residual", "irregular", "individual-sparse", "block-sparse"],
)
def test_xavier_scales_every_actual_affine(law: str, family: str) -> None:
    request = p.NetworkSamplingRequest(
        3,
        (5, 2, 1),
        families=(family,),
        weight_laws=(law,),
        fan_in=False,
        weight_scale=1.7,
        skip_probability=1.0,
    )
    sample = p.sample_network(
        request, named_rng=np.random.default_rng(7), raw_rng=np.random.default_rng(19)
    )
    for block in sample.function.blocks:
        affines = (*block.experts, *(skip.affine for skip in block.skips))
        if block.gate is not None:
            affines += (block.gate,)
        for affine in affines:
            assert affine.multiplier == 1.7 * math.sqrt(
                2.0 / (affine.input_width + affine.output_width)
            )
            if law == "xavier-uniform":
                assert np.abs(affine.matrix).max() <= math.sqrt(3)
    sample.validate_replay()


@pytest.mark.parametrize("law", ["xavier-normal", "xavier-uniform"])
@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_xavier_independent_raw_and_forward_oracle(law: str, engine: str) -> None:
    rng = np.random.Generator(getattr(np.random, engine)(51))
    oracle = np.random.Generator(getattr(np.random, engine)(51))
    sample = p.sample_network(
        p.NetworkSamplingRequest(
            3,
            (2,),
            families=("dense",),
            weight_laws=(law,),
            fan_in=False,
            weight_scale=1.3,
            bias_scale=0.4,
        ),
        named_rng=np.random.default_rng(3),
        raw_rng=rng,
    )
    weights = (
        oracle.normal(size=(2, 3))
        if law == "xavier-normal"
        else oracle.uniform(-math.sqrt(3), math.sqrt(3), size=(2, 3))
    )
    bias = oracle.normal(size=2) * 0.4
    affine = sample.function.blocks[0].experts[0]
    np.testing.assert_array_equal(affine.matrix, weights)
    np.testing.assert_array_equal(affine.bias, bias)
    np.testing.assert_array_equal(rng.random(5), oracle.random(5))
    x = np.array([[1.0, -2.0, 0.3], [-0.4, 0.5, 2.0]])
    expected = x @ (weights * (1.3 * math.sqrt(2 / 5))).T + bias
    np.testing.assert_allclose(
        p.evaluate_frozen_function(sample.function, torch.tensor(x)), expected, rtol=1e-13
    )


def test_xavier_archive_replay_and_ambiguous_scaling_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Xavier"):
        p.NetworkSamplingRequest(2, (3, 1), weight_laws=("xavier-normal",))
    request = p.NetworkSamplingRequest(
        2, (3, 1), families=("dense",), weight_laws=("xavier-uniform",), fan_in=False
    )
    with pytest.raises(ValueError, match="Source mask"):
        replace(request, families=("individual-sparse",), mask_profile="p1-individual")
    sample = p.sample_network(
        request, named_rng=np.random.default_rng(3), raw_rng=np.random.default_rng(5)
    )
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    recipe = p.NetworkRecipe(controls, sample)
    task = p.generate_task(recipe, seed=7, task_id=11)
    path = tmp_path / "xavier.zip"
    g.save_group(path, [(11, task)], max_bytes=4 * 1024**2)
    loaded = next(g.load_group(path))
    reopened = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert reopened == recipe
    replay = p.generate_task(reopened, seed=7, task_id=11)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.scores, task.scores)
    assert torch.equal(replay.targets, task.targets)
    forged = asdict(recipe)
    forged["network"]["request"]["weight_laws"] = ("normal",)
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(forged)

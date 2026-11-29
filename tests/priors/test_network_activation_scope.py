"""P1 shared and mixed layer activation scopes affect actual emitted values."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from r0.modules import priors as p


@pytest.mark.parametrize("homogeneous", [False, True])
@pytest.mark.parametrize("output_activation", [False, True])
def test_activation_scope_literal_forward_and_archive(
    homogeneous: bool, output_activation: bool
) -> None:
    options = (p.CausalActivation("tanh"), p.CausalActivation("relu"))
    sampled = p.sample_network(
        p.NetworkSamplingRequest(
            2,
            (3,) * 12 + (1,),
            families=("dense",),
            activations=options,
            homogeneous=homogeneous,
            output_activation=output_activation,
        ),
        named_rng=np.random.default_rng(91),
        raw_rng=np.random.default_rng(113),
    )
    function = sampled.function
    active = function.blocks if output_activation else function.blocks[:-1]
    chosen = [block.experts[0].activation for block in active]
    assert all(activation in options for activation in chosen)
    assert len(set(chosen)) == (1 if homogeneous else 2)
    if not output_activation:
        assert function.blocks[-1].experts[0].activation == p.CausalActivation()

    x = np.array([[-2.0, 0.5], [0.3, -0.7], [1.0, 2.0]])
    expected = x.copy()
    for block in function.blocks:
        affine = block.experts[0]
        expected = expected @ (np.array(affine.matrix) * affine.multiplier).T + affine.bias
        if affine.activation == options[0]:
            expected = np.tanh(expected)
        elif affine.activation == options[1]:
            expected = np.maximum(expected, 0)
    np.testing.assert_allclose(
        p.evaluate_frozen_function(function, torch.tensor(x)), expected, rtol=1e-13, atol=1e-13
    )
    assert p.frozen_function_from_dict(asdict(function)) == function
    sampled.validate_replay()

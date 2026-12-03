"""Authored Beta shape laws retain exact draws and frozen network archive custody."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


def profile():
    return p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("dense",)),
        depth=p.NetworkBetaPrior(alpha=1.1, beta=2, low=2, high=5, rounded=True),
        width=p.NetworkBetaPrior(alpha=2, beta=4, low=3, high=8, rounded=True),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=5,
        max_hidden_width=8,
    )


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_beta_scaling_rounding_and_exact_stream_oracle(engine: Any):
    rng, oracle = np.random.Generator(engine(72)), np.random.Generator(engine(72))
    expected: list[int] = []
    for a, b, low, high in [(1.1, 2, 2, 5), (2, 4, 3, 8)]:
        x, y = oracle.gamma(a), oracle.gamma(b)
        expected.append(round(low + (high - low) * x / (x + y)))
    sampled = p.sample_hyperprior_network(
        profile(),
        hyper_rng=rng,
        named_rng=np.random.default_rng(8),
        raw_rng=np.random.default_rng(9),
    )
    assert sampled.request.widths == (expected[1],) * expected[0] + (1,)
    assert len(sampled.hyper_raw) == 4
    assert all(item.quantile is None for item in sampled.parameters)
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    sampled.validate_replay()
    task = p.LinearRecipe(rows=16, context_rows=6, features=2, signal_features=2, active_features=2)
    recipe = p.NetworkRecipe(task, sampled)
    generated = p.generate_task(recipe, seed=7, task_id=11)
    assert p.recipe_from_dict(json.loads(generated.recipe_json)["recipe"]) == recipe


@pytest.mark.parametrize(
    "changes",
    [
        {"alpha": 0},
        {"beta": -1},
        {"alpha": float("nan")},
        {"beta": True},
        {"low": 1, "high": 1},
        {"choices": (1.0,)},
        {"family": "fixed"},
        {"version": "network-scalar-prior-v1"},
    ],
)
def test_beta_invalid_laws_rejected(changes: dict[str, Any]):
    with pytest.raises(ValueError, match="Beta"):
        p.NetworkBetaPrior(**changes)


def test_beta_operational_rejection_restores_all_streams():
    request = replace(profile(), depth=p.NetworkBetaPrior(low=10, high=11, rounded=True))
    streams = [np.random.default_rng(seed) for seed in (1, 2, 3)]
    before = [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams]
    with pytest.raises(ValueError, match="operational cap"):
        p.sample_hyperprior_network(
            request, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    assert before == [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams]


def test_old_scalar_wire_shape_has_no_beta_fields():
    assert asdict(p.NetworkScalarPrior()) == dict(
        family="fixed",
        low=1.0,
        high=1.0,
        offset=0.0,
        rounded=False,
        choices=(),
        version="network-scalar-prior-v1",
    )

"""Authored Beta dropout is unscaled, construction-frozen, and replay-bound."""

import hashlib
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p


def profile(alpha: float = 1.1, beta: float = 1.4):
    return p.NetworkDropoutHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("individual-sparse",), dropout=0.0),
        depth=p.NetworkScalarPrior("fixed", 2.0, 2.0),
        width=p.NetworkScalarPrior("fixed", 4.0, 4.0),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=2,
        max_hidden_width=4,
        dropout=p.NetworkBetaPrior(alpha=alpha, beta=beta),
    )


@pytest.mark.parametrize("shapes", [(1.1, 1.4), (1.1, 2), (1.1, 4), (2, 1.4), (2, 4)])
def test_paper_shape_choices_match_independent_gamma_ratio(shapes: tuple[float, float]) -> None:
    oracle = np.random.default_rng(72)
    x, y = oracle.gamma(shapes[0]), oracle.gamma(shapes[1])
    streams = [np.random.default_rng(s) for s in (72, 8, 9)]
    sampled = p.sample_hyperprior_network(
        profile(*shapes), hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
    )
    assert sampled.request.dropout == x / (x + y)
    assert sampled.request.dropout_profile == "fixed"
    assert sampled.parameters[-1].role == "dropout"
    assert len(sampled.hyper_raw) == 2
    np.testing.assert_equal(streams[0].bit_generator.state, oracle.bit_generator.state)
    sampled.validate_replay()


def sample(request: p.NetworkHyperpriorRequest, seed: int = 72) -> p.SampledHyperpriorNetwork:
    return p.sample_hyperprior_network(
        request,
        hyper_rng=np.random.default_rng(seed),
        named_rng=np.random.default_rng(8),
        raw_rng=np.random.default_rng(9),
    )


def test_unscaled_rate_and_literal_frozen_edge_masks() -> None:
    from r0.modules.priors.lib.network_evaluation import evaluate_network

    # Explicit beyond-paper shapes give a deterministic high-rate witness.
    network = sample(profile(100, 1))
    assert network.request.dropout > 0.9
    masks = [r for r in network.raw if r.role.endswith("-mask")]
    assert len(masks) == len(network.function.blocks)
    for block, raw in zip(network.function.blocks, masks, strict=True):
        expected = np.array(raw.values).reshape(raw.shape) >= network.request.dropout
        np.testing.assert_array_equal(block.experts[0].mask, expected)
    x = torch.tensor([[1.0, -2.0], [1.0, -2.0], [3.0, 4.0]], dtype=torch.float64)
    y = evaluate_network(network.function, x)
    assert torch.equal(y[0], y[1])
    assert torch.equal(y, torch.cat([evaluate_network(network.function, row[None]) for row in x]))
    assert torch.equal(y.flip(0), evaluate_network(network.function, x.flip(0)))
    restored = p.hyperprior_request_from_dict(asdict(network.profile), limits=p.CausalLimits())
    assert restored == network.profile
    assert sample(restored) == network


@pytest.mark.parametrize(
    "changes",
    [
        {"low": 0.1},
        {"high": 0.9},
        {"offset": 0.1},
        {"rounded": True},
    ],
)
def test_dropout_rejects_scaled_or_rounded_laws(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Beta dropout"):
        replace(profile(), dropout=p.NetworkBetaPrior(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"families": ("dense",)},
        {"dropout": 0.5},
        {"dropout_profile": "p1-beta"},
        {"mask_profile": "p1-individual", "fan_in": False},
    ],
)
def test_unused_or_clipped_mask_compositions_rejected(changes: dict[str, Any]) -> None:
    request = profile()
    with pytest.raises(ValueError, match="Beta dropout"):
        replace(request, template=replace(request.template, **changes))


def test_failed_beta_draw_rolls_back_three_streams() -> None:
    request = profile(1e-300, 1e-300)
    streams = [np.random.default_rng(s) for s in (72, 8, 9)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    with pytest.raises(ValueError, match="Beta gamma ratio"):
        p.sample_hyperprior_network(
            request, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]


@pytest.mark.parametrize("field", ["shape", "rate", "mask", "raw"])
def test_saved_dropout_replay_rejects_changed_custody(field: str) -> None:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    data = json.loads(json.dumps(asdict(p.NetworkRecipe(task, sample(profile())))))
    network = data["network"]
    if field == "shape":
        network["profile"]["dropout"]["alpha"] += 1
    elif field == "rate":
        network["request"]["dropout"] += 0.01
    elif field == "raw":
        network["hyper_raw"][0]["values"][0] += 0.01
    else:
        mask = network["function"]["blocks"][0]["experts"][0]["mask"]
        mask[0][0] = not mask[0][0]
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(data)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("fixed", "445c9ce21d3a80903a5699aaa154b83ff33e8f116c4b311760a6a2922a76843d"),
        ("p1-beta", "a560a168ceccc9a2d7035b0411fda51f56af04bd3b073b69af1a6d773829bb93"),
    ],
)
def test_legacy_wire_and_stream_snapshots_unchanged(kind: str, expected: str) -> None:
    request = p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(
            2, (1,), families=("individual-sparse",), dropout=0.5, dropout_profile=kind
        ),
        depth=p.NetworkScalarPrior("fixed", 2.0, 2.0),
        width=p.NetworkScalarPrior("fixed", 4.0, 4.0),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=2,
        max_hidden_width=4,
    )
    wire = json.dumps(
        asdict(sample(request)), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert hashlib.sha256(wire.encode()).hexdigest() == expected
    assert "dropout" not in asdict(request)

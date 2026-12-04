"""Pinned PFN integer bins are distinct from affine rounding of Beta scalars."""

from pathlib import Path
from typing import Any

import pytest

from r0.modules import priors as p


@pytest.mark.parametrize(("unit", "expected"), [(0.1, 2), (0.25, 2), (0.5, 4), (0.75, 4), (0.9, 5)])
def test_source_bin_boundaries_keep_round_before_minimum(unit: float, expected: int) -> None:
    prior = p.NetworkBetaIntegerPrior(alpha=1.1, beta=2.0, minimum=2, maximum=5)
    assert prior.quantize(unit) == expected


@pytest.mark.parametrize("engine", ["PCG64", "Philox", "MT19937"])
def test_integer_laws_drive_architecture_and_replay_owned_stream(engine: str) -> None:
    from dataclasses import asdict

    import numpy as np

    request = p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("dense",)),
        depth=p.NetworkBetaIntegerPrior(alpha=1.1, beta=2.0, minimum=2, maximum=5),
        width=p.NetworkBetaIntegerPrior(alpha=2.0, beta=4.0, minimum=3, maximum=8),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=5,
        max_hidden_width=8,
    )
    rng = np.random.Generator(getattr(np.random, engine)(42))
    oracle = np.random.Generator(getattr(np.random, engine)(42))
    a, b = oracle.gamma(1.1), oracle.gamma(2.0)
    expected_depth = 2 + int(4 * a / (a + b))
    a, b = oracle.gamma(2.0), oracle.gamma(4.0)
    expected_width = 3 + int(6 * a / (a + b))
    sampled = p.sample_hyperprior_network(
        request, hyper_rng=rng, named_rng=np.random.default_rng(2), raw_rng=np.random.default_rng(3)
    )
    assert sampled.request.widths == (expected_width,) * expected_depth + (1,)
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    sampled.validate_replay()
    assert p.hyperprior_request_from_dict(asdict(request), limits=p.CausalLimits()) == request


def test_integer_profile_survives_saved_archive_and_rejects_changed_bins(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    import numpy as np
    import torch

    from r0.modules import generation as g

    profile = p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("dense",)),
        depth=p.NetworkBetaIntegerPrior(minimum=1, maximum=3),
        width=p.NetworkBetaIntegerPrior(minimum=2, maximum=4),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=3,
        max_hidden_width=4,
    )
    sampled = p.sample_hyperprior_network(
        profile,
        hyper_rng=np.random.default_rng(42),
        named_rng=np.random.default_rng(2),
        raw_rng=np.random.default_rng(3),
    )
    recipe = p.NetworkRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        sampled,
    )
    task = p.generate_task(recipe, seed=7, task_id=11)
    archive = tmp_path / "bins.zip"
    g.save_group(archive, [(11, task)], max_bytes=2_000_000)
    reopened = next(g.load_group(archive))
    assert reopened.recipe_json == task.recipe_json
    assert torch.equal(reopened.inputs, task.inputs)
    assert torch.equal(reopened.targets, task.targets)
    forged = json.loads(json.dumps(asdict(recipe)))
    forged["network"]["profile"]["depth"]["maximum"] = 4
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(forged)


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum": True},
        {"minimum": -1},
        {"minimum": 5, "maximum": 4},
        {"maximum": 2**53},
        {"alpha": 0},
        {"beta": float("inf")},
        {"rounded": True},
        {"offset": 1},
        {"low": 1},
        {"high": 2},
        {"family": "beta"},
        {"version": "network-beta-prior-v1"},
    ],
)
def test_ambiguous_or_invalid_integer_laws_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Beta integer prior"):
        p.NetworkBetaIntegerPrior(**changes)


@pytest.mark.parametrize("unit", [0.0, 1.0, -0.1, 1.1, float("nan"), True])
def test_collapsed_or_invalid_fraction_is_not_clipped(unit: float) -> None:
    with pytest.raises(ValueError, match="strictly inside"):
        p.NetworkBetaIntegerPrior().quantize(unit)


def test_operational_cap_failure_restores_all_streams() -> None:
    import copy

    import numpy as np

    profile = p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("dense",)),
        depth=p.NetworkBetaIntegerPrior(minimum=20, maximum=30),
        width=p.NetworkScalarPrior("fixed", 2, 2),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
    )
    streams = [np.random.default_rng(seed) for seed in range(3)]
    before = [copy.deepcopy(rng.bit_generator.state) for rng in streams]
    with pytest.raises(ValueError, match="operational cap"):
        p.sample_hyperprior_network(
            profile, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    for stream, expected in zip(streams, before, strict=True):
        np.testing.assert_equal(stream.bit_generator.state, expected)

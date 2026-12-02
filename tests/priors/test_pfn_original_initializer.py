"""Original PFN parameter masks include the first bias, not the first matrix."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("engine", ["PCG64", "Philox", "MT19937"])
def test_source_parameter_oracle_and_complete_replay(engine: str) -> None:
    request = p.NetworkSamplingRequest(
        3,
        (5, 2),
        families=("individual-sparse",),
        mask_profile="pfn-original-individual",
        weight_scale=0.4,
        bias_scale=0,
        dropout=0.7,
        fan_in=False,
        scale_exponent=1,
    )
    rng = np.random.Generator(getattr(np.random, engine)(42))
    oracle = np.random.Generator(getattr(np.random, engine)(42))
    result = p.sample_network(request, named_rng=np.random.default_rng(7), raw_rng=rng)
    incoming = 3
    for index, block in enumerate(result.function.blocks):
        affine = block.experts[0]
        width = request.widths[index]
        weights = oracle.normal(size=(width, incoming))
        weight_keep = oracle.random((width, incoming)) >= (0 if index == 0 else 0.7)
        bias = oracle.normal(size=width) * (0.4 / 0.3)
        bias_keep = oracle.random(width) >= 0.7
        np.testing.assert_array_equal(affine.matrix, weights)
        np.testing.assert_array_equal(affine.mask, weight_keep)
        np.testing.assert_allclose(affine.bias, bias * bias_keep, rtol=1e-14)
        assert affine.multiplier == pytest.approx(0.4 if index == 0 else 0.4 / 0.3)
        if index == 0:
            assert np.all(weight_keep)
            assert not np.all(bias_keep)
        incoming = width
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    result.validate_replay()
    import torch

    x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=torch.float64)
    y = p.evaluate_frozen_function(result.function, x)
    assert torch.equal(y[0], y[1])
    torch.testing.assert_close(
        y,
        torch.cat([p.evaluate_frozen_function(result.function, row[None]) for row in x]),
        rtol=1e-14,
        atol=1e-14,
    )


def profile() -> p.NetworkDropoutHyperpriorRequest:
    return p.NetworkDropoutHyperpriorRequest(
        p.NetworkSamplingRequest(
            2,
            (1,),
            families=("individual-sparse",),
            mask_profile="pfn-original-individual",
            bias_scale=0,
            dropout=0,
            fan_in=False,
            scale_exponent=1,
        ),
        depth=p.NetworkScalarPrior("fixed", 2, 2),
        width=p.NetworkScalarPrior("fixed", 4, 4),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        dropout=p.NetworkBetaPrior(alpha=100, beta=1),
        max_hidden_blocks=2,
        max_hidden_width=4,
    )


def test_sampled_rate_is_unclipped_and_archive_roundtrips(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    import torch

    from r0.modules import generation as g

    request = profile()
    sampled = p.sample_hyperprior_network(
        request,
        hyper_rng=np.random.default_rng(72),
        named_rng=np.random.default_rng(8),
        raw_rng=np.random.default_rng(9),
    )
    assert sampled.request.dropout > 0.99
    assert sampled.function.blocks[1].experts[0].multiplier == pytest.approx(
        0.1 / (1 - sampled.request.dropout)
    )
    assert p.hyperprior_request_from_dict(asdict(request), limits=p.CausalLimits()) == request
    task = p.generate_task(
        p.NetworkRecipe(
            p.LinearRecipe(
                rows=16, context_rows=8, features=2, signal_features=2, active_features=2
            ),
            sampled,
        ),
        seed=7,
        task_id=11,
    )
    archive = tmp_path / "pfn.zip"
    g.save_group(archive, [(11, task)], max_bytes=2_000_000)
    reopened = next(g.load_group(archive))
    assert reopened.recipe_json == task.recipe_json
    assert torch.equal(reopened.targets, task.targets)
    forged = json.loads(json.dumps(asdict(sampled)))
    forged["raw"][-1]["values"][0] += 0.1
    recipe = json.loads(
        json.dumps(
            asdict(
                p.NetworkRecipe(
                    p.LinearRecipe(
                        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
                    ),
                    sampled,
                )
            )
        )
    )
    recipe["network"] = forged
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(recipe)


@pytest.mark.parametrize(
    "changes",
    [
        {"bias_scale": 0.2},
        {"scale_exponent": 0.5},
        {"dropout": 1},
        {"dropout_profile": "p1-beta"},
        {"fan_in": True},
        {"weight_laws": ("uniform",)},
    ],
)
def test_ambiguous_source_settings_rejected(changes: dict[str, Any]) -> None:
    from dataclasses import replace

    with pytest.raises(ValueError, match="Original PFN|Source mask profiles"):
        replace(profile().template, **changes)


def test_unused_bias_hyperlaw_rejected() -> None:
    from dataclasses import replace

    with pytest.raises(ValueError, match="unused"):
        replace(profile(), bias_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1))


def test_collapsed_rate_restores_all_streams() -> None:
    import copy
    from dataclasses import replace

    request = replace(profile(), dropout=p.NetworkBetaPrior(alpha=1e300, beta=1e-300))
    streams = [np.random.default_rng(seed) for seed in range(3)]
    before = [copy.deepcopy(rng.bit_generator.state) for rng in streams]
    with pytest.raises(ValueError, match="Original PFN|dropout"):
        p.sample_hyperprior_network(
            request, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    for stream, expected in zip(streams, before, strict=True):
        np.testing.assert_equal(stream.bit_generator.state, expected)

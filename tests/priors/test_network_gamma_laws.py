"""Shape/scale Gamma network weights and internal innovation statistics."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def profile():
    return p.NetworkHyperpriorRequest(
        p.NetworkSamplingRequest(2, (1,), families=("dense",)),
        depth=p.NetworkScalarPrior("fixed", 2, 2),
        width=p.NetworkScalarPrior("fixed", 3, 3),
        weight_scale=p.NetworkGammaPrior(concentration=3.5, scale=0.07),
    )


def network(seed: int = 42):
    return p.sample_hyperprior_network(
        profile(),
        hyper_rng=np.random.default_rng(seed),
        named_rng=np.random.default_rng(2),
        raw_rng=np.random.default_rng(3),
    )


def task_controls():
    return p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)


def noise_request(**changes: Any):
    return p.NetworkInnovationRequest(
        p.NetworkGammaPrior(concentration=1.8, scale=0.05), scale_scope="per-channel", **changes
    )


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_gamma_weight_scale_matches_independent_stream(engine: Any):
    rng, oracle = np.random.Generator(engine(42)), np.random.Generator(engine(42))
    expected = oracle.gamma(3.5) * 0.07
    sampled = p.sample_hyperprior_network(
        profile(),
        hyper_rng=rng,
        named_rng=np.random.default_rng(2),
        raw_rng=np.random.default_rng(3),
    )
    assert sampled.request.weight_scale == expected
    weight = sampled.parameters[-1]
    assert (weight.role, weight.quantile, weight.value) == ("weight", None, expected)
    (draw,) = sampled.hyper_raw
    assert dict(draw.parameters) == {"concentration": 3.5}
    assert float(draw.array()) * 0.07 == expected
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    sampled.validate_replay()


def test_gamma_weight_same_seed_same_draws_and_archive_replay(tmp_path: Path):
    sampled = network()
    assert network() == sampled
    assert network(43).request.weight_scale != sampled.request.weight_scale
    recipe = p.NetworkRecipe(task_controls(), sampled)
    task = p.generate_task(recipe, seed=7, task_id=11)
    path = tmp_path / "gamma-weight.zip"
    g.save_group(path, [(11, task)], max_bytes=4 * 1024**2)
    loaded = next(g.load_group(path))
    reopened = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert reopened == recipe
    replay = p.generate_task(reopened, seed=7, task_id=11)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.scores, task.scores)
    forged = asdict(recipe)
    forged["network"]["profile"]["weight_scale"]["concentration"] = 3.6
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(forged)


def test_gamma_innovation_scales_match_independent_stream():
    source = p.NetworkRecipe(task_controls(), network())
    oracle = np.random.default_rng(4)
    widths = [b.output_width for b in source.function.blocks]
    expected = [tuple(oracle.gamma(1.8) * 0.05 for _ in range(w)) for w in widths]
    recipe = p.sample_network_innovations(
        source, noise_request(), statistics_rng=np.random.default_rng(4)
    )
    assert recipe.plan is not None
    assert recipe.sampling is not None
    assert [stage.scales for stage in recipe.plan.stages if stage] == expected
    assert len(recipe.sampling.raw) == sum(widths)
    assert all(v.quantile is None for v in recipe.sampling.parameters)
    recipe.sampling.validate_replay(source)
    again = p.sample_network_innovations(
        source, noise_request(), statistics_rng=np.random.default_rng(4)
    )
    assert again == recipe


@pytest.mark.parametrize(
    "law",
    [
        p.NetworkGammaPrior(concentration=1.8, scale=0.05),
        p.NetworkBetaPrior(alpha=2, beta=5, low=0.01, high=0.3),
    ],
)
def test_authored_innovation_law_archive_replay(law: Any, tmp_path: Path):
    source = p.NetworkRecipe(task_controls(), network())
    request = replace(noise_request(), scale=law)
    assert p.network_innovation_request_from_dict(asdict(request)) == request
    recipe = p.sample_network_innovations(source, request, statistics_rng=np.random.default_rng(4))
    task = p.generate_task(recipe, seed=7, task_id=12)
    path = tmp_path / "gamma-noise.zip"
    g.save_group(path, [(12, task)], max_bytes=4 * 1024**2)
    loaded = next(g.load_group(path))
    reopened = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert reopened == recipe
    replay = p.generate_task(reopened, seed=7, task_id=12)
    assert torch.equal(replay.scores, task.scores)
    assert torch.equal(replay.targets, task.targets)
    assert p.explain_generation(loaded, [0, 15])["nodes"]
    forged = asdict(recipe)
    forged["sampling"]["request"]["scale"]["offset"] = 0.01
    with pytest.raises(ValueError, match="replay|differ"):
        p.recipe_from_dict(forged)


@pytest.mark.parametrize(
    "changes",
    [
        {"concentration": 1e-3, "scale": 1e-6},
        {"concentration": 250.0, "scale": 4.0, "rounded": True, "offset": -1.0},
    ],
)
def test_gamma_valid_laws_round_trip(changes: dict[str, Any]):
    prior = p.NetworkGammaPrior(**changes)
    request = replace(profile(), weight_scale=prior)
    decoded = p.hyperprior_request_from_dict(asdict(request), limits=p.CausalLimits())
    assert decoded == request


@pytest.mark.parametrize(
    "changes",
    [
        {"concentration": 0},
        {"concentration": -2.0},
        {"concentration": float("nan")},
        {"concentration": True},
        {"scale": 0},
        {"scale": -1},
        {"scale": float("inf")},
        {"offset": float("inf")},
        {"low": 0},
        {"rounded": 1},
        {"choices": (1.0,)},
        {"family": "beta"},
        {"version": "network-scalar-prior-v1"},
    ],
)
def test_gamma_invalid_law_rejected(changes: dict[str, Any]):
    with pytest.raises(ValueError, match="Gamma"):
        p.NetworkGammaPrior(**changes)


def test_gamma_overflow_rolls_back_all_streams():
    request = replace(profile(), weight_scale=p.NetworkGammaPrior(concentration=100, scale=1e308))
    streams = [np.random.default_rng(i) for i in (1, 2, 3)]
    before = [json.dumps(r.bit_generator.state) for r in streams]
    with pytest.raises(ValueError, match="nonfinite scalar"):
        p.sample_hyperprior_network(
            request, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    assert before == [json.dumps(r.bit_generator.state) for r in streams]


def test_negative_offset_innovation_scale_rejected_without_publishing_draws():
    source = p.NetworkRecipe(task_controls(), network())
    request = replace(
        noise_request(), scale=p.NetworkGammaPrior(concentration=1.0, scale=1e-9, offset=-1.0)
    )
    rng = np.random.default_rng(4)
    before = json.dumps(rng.bit_generator.state)
    with pytest.raises(ValueError, match="negative"):
        p.sample_network_innovations(source, request, statistics_rng=rng)
    assert json.dumps(rng.bit_generator.state) == before

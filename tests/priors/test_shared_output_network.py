"""One width draw supplies every P1 latent layer without changing legacy requests."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def request():
    return p.NetworkSharedOutputHyperpriorRequest(
        p.NetworkSamplingRequest(
            2, (1,), families=("dense",), activations=(p.CausalActivation("tanh"),)
        ),
        depth=p.NetworkScalarPrior("fixed", 3, 3),
        width=p.NetworkScalarPrior("choice", choices=(4.0, 7.0, 9.0)),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        max_hidden_blocks=3,
        max_hidden_width=9,
    )


def test_shared_output_has_one_width_draw_and_exact_total_depth():
    oracle = np.random.default_rng(42)
    width = (4, 7, 9)[int(oracle.integers(3))]
    rng = np.random.default_rng(42)
    result = p.sample_hyperprior_network(
        request(),
        hyper_rng=rng,
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
    )
    assert result.request.widths == (width,) * 3
    assert [v.role for v in result.parameters] == ["depth", "width:0", "weight"]
    assert rng.bit_generator.state == oracle.bit_generator.state
    result.validate_replay()
    assert (
        p.hyperprior_request_from_dict(asdict(request()), limits=request().template.limits)
        == request()
    )


def test_single_layer_still_draws_width_and_caps_roll_back():
    req = replace(request(), depth=p.NetworkScalarPrior("fixed", 1, 1))
    streams = [np.random.default_rng(i) for i in range(3)]
    result = p.sample_hyperprior_network(
        req, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
    )
    assert len(result.request.widths) == 1
    assert result.request.widths[0] in (4, 7, 9)
    bad = replace(req, width=p.NetworkScalarPrior("fixed", 10, 10))
    before = [json.dumps(s.bit_generator.state) for s in streams]
    with pytest.raises(ValueError, match="operational cap"):
        p.sample_hyperprior_network(
            bad, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
        )
    assert [json.dumps(s.bit_generator.state) for s in streams] == before
    with pytest.raises(ValueError, match="shared"):
        replace(req, width_scope="per-hidden-block")


def test_legacy_fixed_output_remains_fixed_and_does_not_draw_single_layer_width():
    req = p.NetworkHyperpriorRequest(
        request().template,
        depth=p.NetworkScalarPrior("fixed", 1, 1),
        depth_semantics="total-blocks",
        width=p.NetworkScalarPrior("choice", choices=(4.0, 7.0, 9.0)),
        weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
    )
    rng = np.random.default_rng(42)
    before = json.dumps(rng.bit_generator.state)
    result = p.sample_hyperprior_network(
        req, hyper_rng=rng, named_rng=np.random.default_rng(1), raw_rng=np.random.default_rng(2)
    )
    assert result.request.widths == (1,)
    assert json.dumps(rng.bit_generator.state) == before


def test_public_construction_composes_sampled_latent_width_with_source_readout(tmp_path: Path):
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    source = {
        "topology": "network-latent-hyperprior",
        "task": asdict(task),
        "root": None,
        "hyperprior": asdict(request()),
    }
    source = {
        "topology": "source-root-network",
        "source": source,
        "profile": asdict(
            p.SourceRootProfile(2, selector="p1-code-normal", presample_gaussian=True)
        ),
        "modes": ["identity", "identity"],
        "calibration_rows": 0,
        "root_seed": "construction",
        "raw_limits": asdict(p.RawDrawLimits()),
    }
    source = {
        "topology": "network-innovations",
        "source": source,
        "plan": None,
        "statistics": asdict(
            p.network_source_innovations(
                source="p1-paper",
                mean=p.NetworkScalarPrior("fixed", 0.0, 0.0),
                scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
            )
        ),
    }
    controls = {
        "topology": "network-observations",
        "source": source,
        "task": asdict(task),
        "selection_seed": "construction",
        "observations": {
            "profile": "p1-paper-block-r0-v1",
            "selection": "block",
            "target": "internal",
            "feature_order": "preserved",
            "raw_limits": asdict(p.RawDrawLimits()),
        },
    }
    run = g.RunRequest(
        task,
        seed=7,
        count=2,
        max_seconds=30,
        max_bytes=8_000_000,
        construction=g.GraphConstruction(
            json.dumps(
                {"topology": "per-task", "source": controls, "version": "per-task-construction-v1"}
            ),
            21,
        ),
    )
    with g.OnlineDatasetStream(run, workers=1) as stream:
        item = next(stream)
        assert item.task.inputs.shape == (16, 2)
        assert item.task.targets.shape == (16,)
        assert item.task.task_type == "regression"
        assert item.task.classes == ()
        path = tmp_path / "sample.zip"
        g.save_group(path, [(item.task_id, item.task)], max_bytes=8_000_000)
        restored = next(g.load_group(path))
        assert restored.recipe_json == item.task.recipe_json
        assert torch.equal(restored.inputs, item.task.inputs)
        assert torch.equal(restored.targets, item.task.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
        state = g.OnlineStreamState.from_dict(stream.state_dict())
        second = next(stream)
        first_network = json.loads(item.task.recipe_json)["recipe"]["observations"]["request"][
            "source"
        ]["source"]["network"]
        second_network = json.loads(second.task.recipe_json)["recipe"]["observations"]["request"][
            "source"
        ]["source"]["network"]
        assert first_network["function"] != second_network["function"]
        stream.acknowledge(second.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0

    with g.OnlineDatasetStream(run, workers=1, state=state) as resumed:
        replayed = next(resumed)
        assert replayed.task.recipe_json == second.task.recipe_json
        assert torch.equal(replayed.task.targets, second.task.targets)
        resumed.acknowledge(replayed.task_id, used_for_training=False)


def test_latent_width_128_needs_no_fake_classes_and_cannot_emit_placeholder():
    limits = p.CausalLimits(parameters=10_000_000, working_bytes=1024**3)
    req = replace(
        request(),
        template=replace(request().template, limits=limits),
        depth=p.NetworkScalarPrior("fixed", 2, 2),
        width=p.NetworkScalarPrior("fixed", 128, 128),
        max_hidden_blocks=1,
        max_hidden_width=128,
    )
    net = p.sample_hyperprior_network(
        req,
        hyper_rng=np.random.default_rng(42),
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    latent = p.LatentNetworkSource(task, net, limits=limits)
    assert latent.function.output_width == 128
    assert latent.task.classes == 0
    tampered = json.loads(json.dumps(asdict(latent)))
    tampered["network"]["profile"]["version"] = "network-hyperprior-request-v1"
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(tampered, limits=limits)
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(latent))), limits=limits) == latent
    with pytest.raises(ValueError, match="observation readout"):
        p.generate_task(latent, seed=7, task_id=0)
    noisy = p.sample_network_innovations(
        latent,
        p.network_source_innovations(
            source="p1-paper",
            mean=p.NetworkScalarPrior("fixed", 0.0, 0.0),
            scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
        ),
        statistics_rng=np.random.default_rng(3),
    )
    with pytest.raises(ValueError, match="observation readout"):
        p.generate_task(noisy, seed=7, task_id=0)
    chosen = p.sample_network_observations(
        p.NetworkObservationRequest(noisy, 2), rng=np.random.default_rng(4)
    )
    result = p.generate_task(p.NetworkObservationRecipe(task, chosen), seed=7, task_id=0)
    assert result.inputs.shape == (16, 2)
    assert result.targets.shape == (16,)
    assert result.classes == ()
    decoded = p.recipe_from_dict(json.loads(result.recipe_json)["recipe"], limits=limits)
    assert torch.equal(p.generate_task(decoded, seed=7, task_id=0).targets, result.targets)


def test_per_task_observation_freshness_refuses_authored_networks():
    source = g.GraphConstruction(
        json.dumps(
            {"topology": "network-observations", "source": {"topology": "network-authored"}}
        ),
        3,
    )
    with pytest.raises(ValueError, match="sampled network source"):
        g.per_task_construction(source)

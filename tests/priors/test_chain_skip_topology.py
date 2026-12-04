"""Conditional MITRA-v2 topology law, retained decisions and public geometry delivery."""

import copy
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("nodes", [3, 5, 7])
@pytest.mark.parametrize("probability", [0.0, 0.4, 1.0])
def test_chain_backbone_and_independent_skip_decisions(nodes: int, probability: float):
    rng = np.random.default_rng(42)
    oracle = copy.deepcopy(rng)
    prior = p.ChainSkipGraphPrior(nodes, skip_probability=probability)
    graph = p.sample_structural_graph(prior, rng=rng)
    expected: list[tuple[int, ...]] = [()]
    for child in range(1, nodes):
        selected = [
            parent
            for parent in range(child - 1)
            if oracle.choice(2, p=(1 - probability, probability)) == 1
        ]
        expected.append((*selected, child - 1))
    assert graph.parents == tuple(expected)
    assert len(graph.raw) == (nodes - 1) * (nodes - 2) // 2
    assert graph.rewrites == ()
    np.testing.assert_array_equal(rng.random(7), oracle.random(7))
    assert graph.replay(np.random.default_rng(42)) == graph
    with pytest.raises(ValueError, match="differs"):
        replace(graph, parents=((),) * nodes).validate()


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_skip_probability_refuses(probability: float):
    with pytest.raises(ValueError, match="chain-skip prior"):
        p.ChainSkipGraphPrior(4, skip_probability=probability)


def test_geometry_archive_replays_chain_and_retains_task_identity():
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.GeometryGraphRequest(
        topology=p.ChainSkipGraphPrior(4),
        task=p.LinearRecipe(
            rows=16, context_rows=8, features=2, signal_features=2, active_features=2
        ),
        width_prior=p.JointWidthPrior(low=1, high=2),
        calibration_rows=4,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        function_prior=functions,
    )
    graph = p.sample_geometry_graph(
        request,
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )
    assert graph.replay() == graph
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(graph))))
    first = p.generate_task(graph, seed=3, task_id=4)
    second = p.generate_task(restored, seed=3, task_id=4)
    assert first.recipe_json == second.recipe_json
    assert first.source_task_id == second.source_task_id
    np.testing.assert_array_equal(first.inputs.numpy(), second.inputs.numpy())
    np.testing.assert_array_equal(first.targets.numpy(), second.targets.numpy())
    assert isinstance(request.topology, p.ChainSkipGraphPrior)
    reservation = p.StructuralTopologyRequest(request.topology).admit(
        p.CausalLimits(), p.RawDrawLimits()
    )
    assert reservation["raw_draws"] == 3
    assert reservation["raw_numbers"] == 3


def test_admission_and_midstream_failure_leave_rng_unchanged():
    rng = np.random.default_rng(19)
    before = copy.deepcopy(rng.bit_generator.state)
    for limits, raw_limits in (
        (p.CausalLimits(nodes=3), p.RawDrawLimits()),
        (p.CausalLimits(), p.RawDrawLimits(draws=1)),
    ):
        with pytest.raises(ValueError, match="limit"):
            p.sample_structural_graph(
                p.ChainSkipGraphPrior(7), rng=rng, limits=limits, raw_limits=raw_limits
            )
        assert rng.bit_generator.state == before

"""Scale-law oracles, record tampering and atomic edge-expansion failure."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from test_edge_innovation_expansion import source

from r0.modules.priors.lib.edge_innovation_sampling import (
    EdgeInnovationPrior,
    SampledEdgeInnovations,
    sample_edge_innovations,
    sampled_edge_innovations_from_dict,
)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("scope", ["shared", "node", "edge", "channel"])
@pytest.mark.parametrize("law", ["uniform", "log_uniform", "constant"])
def test_scale_oracle_and_complete_replay(engine: str, scope: str, law: str):
    rng = np.random.Generator(getattr(np.random, engine)(37))
    oracle = copy.deepcopy(rng)
    prior = EdgeInnovationPrior(0.1, 0.1 if law == "constant" else 2.0, law, scope)
    result = sample_edge_innovations(source("product"), prior, rng=rng)
    expected: list[float] = []
    for _ in range(1 if scope in ("shared", "node") else 2):
        if law == "constant":
            expected.append(0.1)
        else:
            u = oracle.uniform(0, 1, size=1)
            expected.append(
                float(
                    (
                        np.exp((1 - u) * np.log(0.1) + u * np.log(2.0))
                        if law == "log_uniform"
                        else (1 - u) * 0.1 + u * 2.0
                    )[0]
                )
            )
    if scope in ("shared", "node"):
        expected *= 2
    np.testing.assert_array_equal(np.asarray(result.expansion.scales[2]).ravel(), expected)
    np.testing.assert_array_equal(rng.random(8), oracle.random(8))
    data = json.loads(json.dumps(asdict(result)))
    assert sampled_edge_innovations_from_dict(data) == result
    data["expansion"]["runtime"]["nodes"][-2]["noise_scale"][0] += 1
    with pytest.raises(ValueError, match="expansion"):
        sampled_edge_innovations_from_dict(data)


def test_edge_sampling_failure_after_real_draws_preserves_rng(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.edge_innovation_sampling as module

    rng = np.random.default_rng(37)
    before = copy.deepcopy(rng)
    original = module.function_record_cost

    def fail_final(value: object, limits: object):
        if isinstance(value, SampledEdgeInnovations):
            assert value.raw
            raise ValueError("late receipt rejection")
        return original(value, limits)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "function_record_cost", fail_final)
    with pytest.raises(ValueError, match="late receipt"):
        sample_edge_innovations(source("max"), EdgeInnovationPrior(), rng=rng)
    np.testing.assert_array_equal(rng.random(8), before.random(8))


def test_generated_edge_envelope_archive_trace_and_resplit(tmp_path: Path):
    from dataclasses import replace

    import torch

    from r0.modules import generation as g
    from r0.modules import priors as p

    graph = sample_edge_innovations(
        source("max"), EdgeInnovationPrior(), rng=np.random.default_rng(3)
    )
    task = p.generate_task(graph, seed=17, task_id=9)
    path = tmp_path / "edges.zip"
    g.save_group(path, [(9, task)], max_bytes=20_000_000)
    loaded = next(g.load_group(path))
    restored = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert restored == graph
    replay = p.generate_task(restored, seed=17, task_id=9)
    for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
        assert torch.equal(getattr(loaded, field), getattr(replay, field))
    trace = p.explain_generation(loaded, [15, 0, 15])
    assert trace["rows"] == [15, 0, 15]
    assert trace["edge_nodes"] == graph.expansion.edge_nodes
    resplit = p.generate_task(
        graph.with_task(replace(graph.task, context_rows=7, split=1)), seed=17, task_id=9
    )
    assert resplit.source_task_id == task.source_task_id
    assert resplit.episode_id != task.episode_id
    assert torch.equal(resplit.inputs, task.inputs)


@pytest.mark.parametrize("scope", ["shared", "node", "edge", "channel"])
def test_scale_sharing_across_nodes_and_vector_channels(scope: str):
    from dataclasses import replace

    from r0.modules import priors as p

    original = source("sum")
    vector = p.FunctionalCausalNode(
        (0, 1),
        p.FrozenParentFunction(
            (p.FrozenLinearFunction(((1.0,), (2.0,))), p.FrozenLinearFunction(((3.0,), (4.0,))))
        ),
    )
    graph = replace(original, nodes=(*original.nodes[:2], vector, vector), target=((3, 0),))
    result = sample_edge_innovations(
        graph, EdgeInnovationPrior(0.0, 1.0, "uniform", scope), rng=np.random.default_rng(41)
    )
    oracle = np.random.default_rng(41)
    expected: list[tuple[tuple[float, ...], ...]] = [(), ()]
    shared = float(oracle.uniform()) if scope == "shared" else 0.0
    for _ in range(2):
        node = float(oracle.uniform()) if scope == "node" else shared
        edges: list[tuple[float, ...]] = []
        for _ in range(2):
            edge = float(oracle.uniform()) if scope == "edge" else node
            values = (
                tuple(float(v) for v in oracle.uniform(size=2))
                if scope == "channel"
                else (edge, edge)
            )
            edges.append(values)
        expected.append(tuple(edges))
    assert result.expansion.scales == tuple(expected)

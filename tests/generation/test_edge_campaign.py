"""Edge portfolio cells vary retained scales and keep numeric/typed source semantics."""

import hashlib
import json
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_edge import edge_campaign_strata
from r0.modules.generation.lib.campaign_edge_sources import edge_campaign_source
from r0.modules.generation.lib.requests import generate_requested

REDUCERS = ("sum", "product", "mean", "max", "logsumexp", "weighted", "mlp")


@cache
def cells() -> tuple[g.CoverageStratum, ...]:
    return edge_campaign_strata(seed=30, minimum=2, limits=None, version="test")


def test_edge_grid_old_requests_plan_roundtrip_and_100m_floors() -> None:
    plan = g.generator_campaign(
        version="generator-campaign-candidate-v9", total=2752, minimum_per_stratum=2, shard_size=2
    )
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v8", total=1408, minimum_per_stratum=2, shard_size=2
    )
    assert len(plan.strata) == 1376
    assert [c.request for c in plan.strata[:704]] == [c.request for c in previous.strata]
    observed: set[tuple[str, str, str, str]] = set()
    for cell in plan.strata[704:]:
        assert cell.request.construction is not None
        data = json.loads(cell.request.construction.controls_json)
        assert data["topology"] == "per-task"
        prior = data["source"]["prior"]
        assert prior["low"] < prior["high"]
        tags = dict(cell.tags)
        observed.add((tags["family"], tags["task"], prior["law"], prior["scope"]))
    assert observed == {
        (f"{r}-{kind}", task, law, scope)
        for r in REDUCERS
        for kind in ("numeric", "typed")
        for task in ("regression", "binary", "multiclass")
        for law in ("uniform", "log_uniform")
        for scope in ("shared", "node", "edge", "channel")
    }
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(
        plan, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in plan.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000


@pytest.mark.parametrize("aggregation", REDUCERS)
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_edge_cells_have_fresh_runtime_and_exact_replay(
    aggregation: str, typed: bool, task_type: str
) -> None:
    family = f"{aggregation}-{'typed' if typed else 'numeric'}"
    key = f"edge-noise.{family}.{task_type}-broad-joint-log_uniform-channel"
    cell = next(c for c in cells() if c.key == key)
    tasks = [generate_requested(cell.request, i) for i in (0, 1)]
    graphs = [p.recipe_from_dict(json.loads(t.recipe_json)["recipe"]) for t in tasks]
    assert isinstance(graphs[0], p.SampledEdgeInnovations)
    assert isinstance(graphs[1], p.SampledEdgeInnovations)
    assert graphs[0].runtime != graphs[1].runtime
    assert graphs[0].expansion.scales != graphs[1].expansion.scales
    for i, (task, graph) in enumerate(zip(tasks, graphs, strict=True)):
        assert isinstance(graph, p.SampledEdgeInnovations)
        assert isinstance(graph.runtime, p.ConvertedCausalRecipe) == typed
        replay = p.generate_task(graph, seed=30, task_id=i)
        torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
        torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)
        torch.testing.assert_close(task.scores, replay.scores, rtol=0, atol=0)
        assert len(task.classes) == (
            0 if task_type == "regression" else 2 if task_type == "binary" else 3
        )


def test_neural_reducer_is_nonlinear_and_keeps_reference_calibration() -> None:
    source = edge_campaign_source(
        "mlp", typed=False, task_type="regression", broad=True, limits=None
    )
    assert isinstance(source, p.FunctionalCausalRecipe)
    function = source.nodes[2].function
    assert isinstance(function, p.FrozenParentFunction)
    assert function.reducer is not None
    assert function.reducer.end_activation
    assert function.reducer.activations[0].kind == "tanh"
    reducer = function.reducer
    x = torch.linspace(-2, 2, reducer.input_width, dtype=torch.float64)[None, :]
    values = p.evaluate_frozen_function(reducer, torch.cat((x, 2 * x, torch.zeros_like(x))))
    assert not torch.allclose(values[1] - values[2], 2 * (values[0] - values[2]))


@pytest.mark.parametrize("kind", ["numeric", "typed"])
def test_edge_guarded_campaign_resume(kind: str, tmp_path: Path) -> None:
    cell = next(
        c for c in cells() if c.key == f"edge-noise.mlp-{kind}.multiclass-broad-joint-uniform-edge"
    )
    plan = g.CoveragePlan((cell,), total=2, shard_size=2)
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["generated"] == 2
    before = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.rglob("data-*.zip")
    }
    assert before
    second = g.run_coverage_shard(plan, 0, tmp_path)
    assert second.returncode == 0, second.stderr
    assert second.summary is not None
    assert second.summary["generated"] == 0
    for path, digest in before.items():
        g.verify_group(Path(path))
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest

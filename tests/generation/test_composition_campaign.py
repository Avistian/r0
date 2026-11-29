"""V13 exact allocation and real shared-table/ordered-stage custody fixtures."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_compositions import composition_campaign_strata
from r0.modules.generation.lib.requests import generate_requested, record_matches

LIMITS = p.CausalLimits(parameters=8_000_000, working_bytes=1024**3)
VERSION = "generator-campaign-candidate-v13"


def cells():
    return composition_campaign_strata(seed=30, minimum=1, limits=LIMITS, version=VERSION)


def test_v13_preserves_v12_and_bounded_exact_100m_json(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args: Any, **kwargs: Any):
        pytest.fail("planning cannot fit tables or generate datasets")

    monkeypatch.setattr(p, "sample_shared_fit_population", forbidden)
    monkeypatch.setattr(p, "generate_task", forbidden)
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v12", causal_limits=LIMITS
    )
    current = g.generator_campaign(version=VERSION, causal_limits=LIMITS)
    old, new = ({s.key: s for s in plan.strata} for plan in (previous, current))
    assert len(new) == len(old) + 48 == 1684
    for key, before in old.items():
        after = new[key]
        assert before.request == after.request
        assert (before.weight, before.minimum) == (after.weight, after.minimum)
        assert dict(before.tags) | {"campaign": VERSION} == dict(after.tags)
    assert sum(a.count for a in g.coverage_allocations(current)) == 100_000_000
    document = current.to_json()
    assert len(document.encode()) < 8 * 1024**2
    restored = g.coverage_plan_from_json(document)
    assert restored.identity == current.identity
    assert restored.to_json() == document
    assert previous.identity != current.identity


@pytest.mark.parametrize("backend", ["rf", "extra_trees", "gbdt", "xgboost"])
@pytest.mark.parametrize("mode", ["full", "shared-bootstrap", "independent-bootstrap"])
def test_shared_policy_oracle_and_ordered_sequence_replay(backend: str, mode: str):
    task_type = "binary" if mode == "shared-bootstrap" else "regression"
    severity = "mild" if mode == "full" else "strong"
    key = f"composition-shared.{backend}.{task_type}.{mode}.{severity}"
    request = next(cell.request for cell in cells() if cell.key == key)
    task = generate_requested(request, 0)
    record = json.loads(task.recipe_json)
    assert record_matches(record, request, 0)
    graph = p.recipe_from_dict(record["recipe"], limits=LIMITS)
    assert isinstance(graph, p.SharedPopulationGraph)
    if task_type == "binary":
        assert graph.source.nodes[3].parents == (1, 2)
        assert graph.source.nodes[3].function == p.FrozenLinearFunction(((0.5, 0.5),))
        assert graph.source.target == ((3, 0),)
    else:
        assert graph.source.observed == ((1, 0),)
    assert isinstance(request.observation, g.OrderedObservationRequest)
    assert record["observation"]["sequence"] == json.loads(request.observation.sequence_json)
    for fit in graph.fits:
        owner = fit.node if mode == "independent-bootstrap" else 0
        oracle = np.random.default_rng(
            np.random.SeedSequence([graph.resampling.seed, 0x534652, owner])
        )
        indices = (
            tuple(range(32)) if mode == "full" else tuple(map(int, oracle.integers(32, size=32)))
        )
        assert fit.indices == indices
        assert fit.inputs == tuple(graph.population.inputs[i] for i in indices)
        assert fit.targets == tuple(graph.population.targets[i] for i in indices)
        assert fit.population_identity == graph.population.identity
    if mode != "independent-bootstrap":
        assert graph.fits[0].indices == graph.fits[1].indices
    if backend == "rf":
        assert json.loads(graph.fits[1].backend_parameters[0])["bootstrap"] is True
        if mode == "full":
            assert graph.fits[1].indices == tuple(range(32))
    clean = p.generate_task(graph, seed=request.seed, task_id=0)
    replay = request.observation.apply(clean, LIMITS)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    assert torch.isfinite(task.inputs).all()


def test_ordered_shared_coverage_archive_resume(tmp_path: Path):
    plan = g.CoveragePlan((cells()[1],), total=1)
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    before = {path: path.read_bytes() for path in tmp_path.rglob("data-*.zip")}
    assert len(before) == 1
    assert g.run_coverage_shard(plan, 0, tmp_path).returncode == 0
    assert before == {path: path.read_bytes() for path in before}
    assert g.inspect_coverage(plan, tmp_path)["totals"]["committed"] == 1

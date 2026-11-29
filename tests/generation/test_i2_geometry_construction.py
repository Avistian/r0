"""Task-addressed graph proposals preserve saved-run and online identities."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches


def request():
    return g.load_request(Path("configs/generation/i2-proposed-geometry-cpu.json"))


def test_100m_plan_does_not_sample_graph_proposals(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("planning must not sample graph proposals")

    monkeypatch.setattr(p, "sample_i2_geometry", forbidden)
    plan = g.CoveragePlan(
        (g.CoverageStratum("i2", replace(request(), count=1)),), total=100_000_000
    )
    assert g.coverage_allocations(plan)[0].count == 100_000_000


def test_actual_fresh_sources_and_frozen_request_matching(monkeypatch: pytest.MonkeyPatch):
    run = request()
    first = generate_requested(run, 0)
    second = generate_requested(run, 1)
    assert first.source_task_id != second.source_task_id
    record = json.loads(first.recipe_json)
    source = p.recipe_from_dict(record["recipe"])
    assert isinstance(source, p.SampledI2Geometry)
    assert source.accepted
    assert source.proposals.selected is not None
    assert 2 <= source.proposals.selected.topology.prior.nodes <= 6

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("matching must not construct or fit mechanisms")

    import r0.modules.priors.lib.joint_graph_materialization as materialization

    monkeypatch.setattr(p, "sample_i2_geometry", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_graph", forbidden)
    assert record_matches(record, run, 0)
    assert not record_matches(record, run, 1)
    assert not record_matches(record, replace(run, seed=20), 0)
    assert run.construction is not None
    assert not record_matches(
        record, replace(run, construction=replace(run.construction, seed=32)), 0
    )
    trace = p.explain_generation(first, [15, 0, 15])
    assert trace["signal_max_error"] == 0
    assert trace["target_max_error"] == 0


def test_gpu_rejected_before_graph_work():
    with pytest.raises(ValueError, match="requires CPU"):
        replace(request(), device="cuda")


def test_online_coverage_i2_matches_offline_identity_and_resumes_unacknowledged():
    run = request()
    plan = g.CoveragePlan((g.CoverageStratum("i2", replace(run, count=1)),), total=2)
    with g.OnlineCoverageStream(plan, workers=2) as stream:
        first = next(stream)
        offline = generate_requested(run, first.task_id)
        assert first.task.recipe_json == offline.recipe_json
        assert torch.equal(first.task.inputs, offline.inputs)
        assert torch.equal(first.task.targets, offline.targets)
        # Graph eligibility is not whole-dataset statistical acceptance.
        assert first.accepted_by_source is None
        stream.acknowledge(first.task_id, used_for_training=False)
        unacknowledged = next(stream)
        state = g.OnlineCoverageState.from_dict(stream.state_dict())
    with g.OnlineCoverageStream(plan, workers=1, state=state) as resumed:
        recovered = next(resumed)
        assert recovered.task_id == unacknowledged.task_id
        assert recovered.task.recipe_json == unacknowledged.task.recipe_json
        assert torch.equal(recovered.task.inputs, unacknowledged.task.inputs)
        assert torch.equal(recovered.task.targets, unacknowledged.task.targets)

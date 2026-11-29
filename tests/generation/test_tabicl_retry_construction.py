"""Retried source CLI planning and archive matching retain retry policy."""

import json
from dataclasses import asdict, replace
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task


def request():
    specification = p.TabICLRetryRequest(
        p.TabICLSourceRequest(
            p.TabICLAddressing(0, 7, 3, 2),
            p.TabICLShapeOptions(
                min_features=2,
                max_features=4,
                min_seq_len=16,
                max_seq_len=24,
            ),
            max_classes=0,
        )
    )
    task = source_planning_task()
    controls = {
        "topology": "tabicl-retried-source",
        "version": "tabicl-retry-construction-r0-v1",
        "task": asdict(task),
        "request": asdict(specification),
    }
    return g.RunRequest(
        task,
        seed=33,
        start=3,
        count=1,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=g.GraphConstruction(json.dumps(controls), 0),
    )


def test_100m_planning_does_not_construct(monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("planning must not construct")

    monkeypatch.setattr(p, "sample_tabicl_retried_source", fail)
    plan = g.CoveragePlan(
        (g.CoverageStratum("retried", replace(request(), start=0)),), total=100_000_000
    )
    assert g.coverage_allocations(g.coverage_plan_from_json(plan.to_json()))[0].count == 100_000_000


def test_real_output_and_resume_matching_without_fresh_sampling(monkeypatch: pytest.MonkeyPatch):
    run = request()
    task = generate_requested(run, 3)
    record = json.loads(task.recipe_json)
    assert record["recipe"]["version"] == "tabicl-retried-source-r0-v1"
    assert json.loads(task.mechanism_json)["accepted"] is True

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("matching must not resample")

    monkeypatch.setattr(p, "sample_tabicl_retried_source", fail)
    assert record_matches(record, run, 3)
    assert not record_matches(record, run, 4)
    assert not record_matches(record, replace(run, seed=34), 3)
    assert run.construction is not None
    controls = json.loads(run.construction.controls_json)
    controls["request"]["max_attempts"] = 99
    changed = replace(
        run, construction=replace(run.construction, controls_json=json.dumps(controls))
    )
    assert not record_matches(record, changed, 3)


def test_gpu_rejected_before_construction():
    with pytest.raises(ValueError, match="requires CPU"):
        replace(request(), device="cuda")

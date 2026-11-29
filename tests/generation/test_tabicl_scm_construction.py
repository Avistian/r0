"""Fresh logical-address SCM runner planning and saved-request binding."""

import json
from dataclasses import asdict, replace
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches, selected_recipe


def request(policy: str = "tree"):
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    specification = p.TabICLFixedSCMRequest(
        p.TabICLAddressing(41, logical_batch_size=7, group_size=3, subgroup_size=2),
        task,
        4,
        mechanism_policy=policy,
    )
    controls = {
        "topology": "tabicl-fixed-scm",
        "version": "tabicl-fixed-scm-construction-r0-v1",
        "task": asdict(task),
        "request": asdict(specification),
    }
    return g.RunRequest(
        task,
        seed=33,
        count=2,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=g.GraphConstruction(json.dumps(controls), 41),
    )


@pytest.mark.parametrize("policy", ["tree", "mix"])
def test_fresh_planning_does_not_construct_tables(monkeypatch: pytest.MonkeyPatch, policy: str):
    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("planning must not construct a table")

    monkeypatch.setattr(p, "sample_tabicl_addressed_scm", fail)
    plan = g.CoveragePlan(
        (g.CoverageStratum("tabicl-scm", replace(request(policy), count=1)),), total=100_000_000
    )
    assert g.coverage_allocations(g.coverage_plan_from_json(plan.to_json()))[0].count == 100_000_000


def test_runner_identity_matches_direct_api_and_archive_without_fresh_sampling(
    monkeypatch: pytest.MonkeyPatch,
):
    run = request()
    assert run.construction is not None
    controls = json.loads(run.construction.controls_json)
    graph = selected_recipe(run, 0)
    assert isinstance(graph, p.TabICLAddressedSCM)
    assert controls["request"] == json.loads(json.dumps(asdict(graph.request)))
    task = generate_requested(run, 0)
    record = json.loads(task.recipe_json)
    assert record_matches(record, run, 0)
    assert record_matches(record, replace(run, group_size=1, count=1), 0)
    assert not record_matches(record, run, 1)
    assert not record_matches(record, replace(run, seed=34), 0)

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("saved matching must not invoke fresh table construction")

    monkeypatch.setattr(p, "sample_tabicl_addressed_scm", fail)
    assert record_matches(record, run, 0)


def test_mismatched_construction_seed_rejected():
    run = request()
    assert run.construction is not None
    with pytest.raises(ValueError, match="seed/task"):
        replace(run, construction=replace(run.construction, seed=42))


def test_gpu_rejected_before_construction():
    with pytest.raises(ValueError, match="requires CPU"):
        replace(request(), device="cuda")


@pytest.fixture(scope="module")
def saved_record():
    return json.loads(generate_requested(request(), 0).recipe_json)


@pytest.mark.parametrize("mutation", ["mode", "seed", "version", "task"])
def test_saved_table_does_not_match_changed_controls(mutation: str, saved_record: dict[str, Any]):
    run = request()
    assert run.construction is not None
    record = saved_record
    controls = json.loads(run.construction.controls_json)
    if mutation == "mode":
        controls["request"]["mechanism_policy"] = "mix"
    elif mutation == "seed":
        controls["request"]["addressing"]["seed"] = 42
    elif mutation == "version":
        controls["request"]["version"] = "unknown"
    else:
        controls["task"]["rows"] += 1
    if mutation == "mode":
        altered = replace(
            run, construction=replace(run.construction, controls_json=json.dumps(controls))
        )
        assert not record_matches(record, altered, 0)
    else:
        message = {"seed": "seed/task", "version": "version differs", "task": "task controls"}[
            mutation
        ]
        with pytest.raises(ValueError, match=message):
            replace(run, construction=replace(run.construction, controls_json=json.dumps(controls)))

"""Dynamic CLI planning, sampled output geometry and saved-address binding."""

import importlib
import json
from dataclasses import asdict, replace
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task


def request(policy: str = "tree"):
    specification = p.TabICLSourceRequest(
        p.TabICLAddressing(0, logical_batch_size=7, group_size=3, subgroup_size=2),
        p.TabICLShapeOptions(min_features=2, max_features=4, min_seq_len=16, max_seq_len=24),
        mechanism_policy=policy,
    )
    task = source_planning_task()
    controls = {
        "topology": "tabicl-source",
        "version": "tabicl-source-construction-r0-v1",
        "task": asdict(task),
        "request": asdict(specification),
    }
    return g.RunRequest(
        task,
        seed=33,
        count=2,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=g.GraphConstruction(json.dumps(controls), 0),
    )


@pytest.mark.parametrize("policy", ["tree", "mlp", "mix"])
def test_dynamic_planning_does_not_generate_or_sample_shapes(
    policy: str, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_shape_sampling as shapes

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("planning must not sample or construct tables")

    monkeypatch.setattr(p, "sample_tabicl_addressed_source", fail)
    monkeypatch.setattr(shapes, "sample_tabicl_shape", fail)
    plan = g.CoveragePlan(
        (g.CoverageStratum("dynamic", replace(request(policy), count=1)),), total=100_000_000
    )
    assert g.coverage_allocations(g.coverage_plan_from_json(plan.to_json()))[0].count == 100_000_000


@pytest.fixture(scope="module")
def saved_record():
    run = request()
    task = generate_requested(run, 0)
    record = json.loads(task.recipe_json)
    recipe = p.recipe_from_dict(record["recipe"])
    assert isinstance(recipe, p.TabICLAddressedSource)
    assert task.inputs.shape == (recipe.shape.rows, recipe.shape.max_features)
    assert task.inputs.shape != (16, 1)  # Planning sentinel is never an output table.
    return record


def test_dynamic_resume_matching_does_not_refit_or_construct(
    saved_record: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    run = request()
    original_import = importlib.import_module

    def no_backend(name: str, *args: Any, **kwargs: Any):
        if name == "xgboost":
            raise AssertionError("saved matching must not import fitting backend")
        return original_import(name, *args, **kwargs)

    def no_construct(*args: Any, **kwargs: Any):
        raise AssertionError("saved matching must not invoke fresh constructor")

    monkeypatch.setattr(importlib, "import_module", no_backend)
    monkeypatch.setattr(p, "sample_tabicl_addressed_source", no_construct)
    assert record_matches(saved_record, run, 0)
    assert record_matches(saved_record, replace(run, count=1, group_size=1), 0)
    assert not record_matches(saved_record, run, 1)
    assert not record_matches(saved_record, replace(run, seed=34), 0)


@pytest.mark.parametrize(("field", "value"), [("is_causal", False), ("mechanism_policy", "mix")])
def test_changed_source_request_rejects_archive(
    field: str, value: Any, saved_record: dict[str, Any]
):
    run = request()
    assert run.construction is not None
    controls = json.loads(run.construction.controls_json)
    controls["request"][field] = value
    altered = replace(
        run, construction=replace(run.construction, controls_json=json.dumps(controls))
    )
    assert not record_matches(saved_record, altered, 0)


def test_changed_shape_policy_rejects_archive(saved_record: dict[str, Any]):
    run = request()
    assert run.construction is not None
    controls = json.loads(run.construction.controls_json)
    controls["request"]["shape_options"]["max_features"] = 5
    altered = replace(
        run, construction=replace(run.construction, controls_json=json.dumps(controls))
    )
    assert not record_matches(saved_record, altered, 0)


def test_wrong_construction_seed_rejected_before_generation():
    run = request()
    assert run.construction is not None
    with pytest.raises(ValueError, match="seed/planning"):
        replace(run, construction=replace(run.construction, seed=1))


def test_gpu_rejected_before_generation():
    with pytest.raises(ValueError, match="requires CPU"):
        replace(request(), device="cuda")

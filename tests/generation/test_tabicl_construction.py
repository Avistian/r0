"""Fresh actual-parent TabICL construction and no-refit saved-request binding."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches, selected_recipe


def request(population: str = "batch-refit-reference", engine: str = "PCG64"):
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    controls = {
        "topology": "tabicl-population-tree",
        "version": "tabicl-population-construction-r0-v1",
        "task": asdict(task),
        "population": population,
        "fit_rows": 16 if population == "independent-ancestors" else None,
        "noise_std": 0.01,
        "pre_sample_noise_std": True,
        "root": None,
        "raw_limits": asdict(p.RawDrawLimits()),
        "engine": engine,
    }
    return g.RunRequest(
        task,
        seed=57,
        count=1,
        max_seconds=60,
        max_bytes=16000000,
        construction=g.GraphConstruction(json.dumps(controls), 28),
    )


def test_planning_admits_fresh_tabicl_without_fitting(monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("planning must not fit a backend")

    monkeypatch.setattr(
        "r0.modules.priors.lib.xgboost_population_graph.fit_population_xgboost", fail
    )
    plan = g.CoveragePlan((g.CoverageStratum("tabicl", request()),), total=100_000_000)
    assert g.coverage_allocations(g.coverage_plan_from_json(plan.to_json()))[0].count == 100_000_000


@pytest.mark.parametrize(
    "population", ["batch-refit-reference", "support-only", "independent-ancestors"]
)
@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_source_helper_identity_and_no_refit_match(
    population: str, engine: str, monkeypatch: pytest.MonkeyPatch
):
    run = request(population, engine)
    graph = selected_recipe(run, 3)
    assert isinstance(graph, p.XGBoostPopulationGraph)
    assert isinstance(run.recipe, p.LinearRecipe)
    streams = [
        np.random.Generator(getattr(np.random, engine)(s))
        for s in np.random.SeedSequence([0x54414249434C, 28, 57, 3]).spawn(4)
    ]
    expected = p.sample_tabicl_population_tree_graph(
        run.recipe,
        seed=58 if population == "independent-ancestors" else 57,
        task_id=3,
        architecture_rng=streams[0],
        parameter_rng=streams[1],
        target_rng=streams[2],
        backend_rng=streams[3],
        population=population,
        fit_rows=16 if population == "independent-ancestors" else None,
        pre_sample_noise_std=True,
    )
    assert json.dumps(asdict(graph), sort_keys=True) == json.dumps(asdict(expected), sort_keys=True)
    task = p.generate_task(graph, seed=57, task_id=3)
    if population != "independent-ancestors":
        rows = task.context_indices.numpy() if population == "support-only" else np.arange(16)
        np.testing.assert_array_equal(graph.fits[0].realization.inputs, task.inputs.numpy()[rows])

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("matching must not refit")

    monkeypatch.setattr(
        "r0.modules.priors.lib.xgboost_population_graph.fit_population_xgboost", fail
    )
    assert record_matches(json.loads(task.recipe_json), run, 3)
    assert run.construction is not None
    assert not record_matches(
        json.loads(task.recipe_json),
        replace(run, construction=replace(run.construction, seed=29)),
        3,
    )


def test_guarded_categorical_generation_resume(tmp_path: Path):
    run = g.categorical_source_request((("tabicl", 1, request()),), seed=57, count=2, group_size=2)
    result = g.run_guarded(run, tmp_path)
    assert result.returncode == 0, result.stderr
    archives = sorted(tmp_path.rglob("data-*.zip"))
    before = [a.read_bytes() for a in archives]
    tasks = [t for a in archives for t in g.load_group(a)]
    assert len({t.source_task_id for t in tasks}) == 2
    for task in tasks:
        p.explain_generation(task, [0])
    again = g.run_guarded(run, tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.summary is not None
    assert again.summary["generated"] == 0
    assert before == [a.read_bytes() for a in archives]


@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
def test_custom_roots_and_task_types(kind: str, classes: int):
    run = request("support-only")
    assert run.construction is not None
    raw = json.loads(run.construction.controls_json)
    task = replace(run.recipe, task_type=kind, classes=classes)
    raw["task"] = asdict(task)
    raw["root"] = asdict(
        p.SourceRootBase(p.SourceRootLaw((p.SourceRootCoordinate("unit_uniform"),) * 2))
    )
    run = replace(
        run, recipe=task, construction=replace(run.construction, controls_json=json.dumps(raw))
    )
    generated = generate_requested(run, 0)
    assert record_matches(json.loads(generated.recipe_json), run, 0)
    assert generated.task_type == kind
    assert bool((generated.inputs >= 0).all())
    assert bool((generated.inputs <= 1).all())


@pytest.mark.parametrize(
    "changes",
    [
        {"fit_rows": 2},
        {"population": "unknown"},
        {"engine": "unknown"},
        {"noise_std": -1},
        {"pre_sample_noise_std": 1},
        {"extra": 0},
        {"version": "unknown"},
    ],
)
def test_malformed_controls_reject_before_generation(changes: dict[str, Any]):
    run = request()
    assert run.construction is not None
    raw = {**json.loads(run.construction.controls_json), **changes}
    with pytest.raises(ValueError, match="TabICL|controls"):
        replace(run, construction=replace(run.construction, controls_json=json.dumps(raw)))


def test_changed_law_cannot_adopt_an_existing_fit():
    run = request()
    task = generate_requested(run, 0)
    assert run.construction is not None
    raw = json.loads(run.construction.controls_json)
    raw["noise_std"] = 0.2
    other = replace(run, construction=replace(run.construction, controls_json=json.dumps(raw)))
    assert not record_matches(json.loads(task.recipe_json), other, 0)

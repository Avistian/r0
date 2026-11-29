"""Sampled parameter custody remains bound to actual-parent fits and saved tasks."""

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest
from gp_root_fixture import gp_root_recipe

from r0.modules import generation as g
from r0.modules import priors as p


def prior(rows: int, inputs: int = 2, outputs: int = 1):
    return p.XGBoostParameterPrior(
        p.PopulationXGBoostPlan(rows=rows, input_width=inputs, output_width=outputs),
        version="population-xgboost-parameter-prior-v1",
    )


class InjectedStreams(TypedDict):
    parameter_rng: np.random.Generator
    target_rng: np.random.Generator
    backend_rng: np.random.Generator


def streams() -> InjectedStreams:
    return {
        "parameter_rng": np.random.default_rng(10),
        "target_rng": np.random.default_rng(11),
        "backend_rng": np.random.default_rng(12),
    }


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "independent-ancestors"]
)
def test_sampled_actual_population_binding_and_replay(family: str, population: str):
    base = gp_root_recipe(family).base
    rows = 8 if population == "support-only" else 16
    graph = p.sample_parameterized_xgboost_population_graph(
        base, ((1, prior(rows)),), population=population, seed=47, task_id=59, **streams()
    )
    assert isinstance(graph, p.SampledXGBoostPopulationGraph)
    sample = graph.parameter_samples[0][1]
    fit = graph.fits[0]
    assert fit.realization.plan == sample.plan
    oracle = np.random.default_rng(10)
    expected = np.minimum(4, [2, 1] + np.floor(oracle.exponential(2, size=2))).astype(int)
    assert (sample.plan.depth, sample.plan.estimators) == tuple(expected)
    original = p.generate_task(base, seed=47, task_id=59)
    np.testing.assert_array_equal(fit.realization.inputs, original.inputs[list(fit.row_ids)])
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(graph)))) == graph
    task = p.generate_task(
        graph, seed=48 if population == "independent-ancestors" else 47, task_id=59
    )
    assert p.validate_xgboost_population_task(task, limits=p.CausalLimits()) == graph
    trace = p.explain_generation(task, [15, 0, 15])
    assert trace["rows"] == [15, 0, 15]
    assert trace["query_refit"] is False
    if family == "functional":
        assert trace["signal_max_error"] == 0


def test_saved_sampled_population_request_resume_without_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    graph = p.sample_parameterized_xgboost_population_graph(
        gp_root_recipe("functional").base,
        ((1, prior(8)),),
        population="support-only",
        seed=47,
        task_id=59,
        **streams(),
    )

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("saved sampled population must not refit")

    monkeypatch.setattr(importlib.import_module("xgboost"), "train", forbidden)
    request = g.RunRequest(graph, seed=47, start=59, count=1, max_seconds=60, max_bytes=10_000_000)
    request = g.request_from_dict(json.loads(json.dumps(asdict(request))))
    first = g.run_generation(request, tmp_path / "run")
    assert first.completed == 1
    assert g.run_generation(request, tmp_path / "run").attempted == 0
    task = p.generate_task(graph, seed=47, task_id=59)
    path = tmp_path / "sampled.zip"
    g.save_group(path, [(59, task)], max_bytes=10_000_000)
    saved = next(g.load_group(path))
    assert (
        json.loads(saved.recipe_json)["recipe"]["parameter_samples"]
        == json.loads(json.dumps(asdict(graph)))["parameter_samples"]
    )
    assert p.validate_xgboost_population_task(saved, limits=p.CausalLimits()) == graph


def two_stage():
    base = gp_root_recipe("functional").base
    assert isinstance(base, p.FunctionalCausalRecipe)
    return replace(
        base,
        nodes=base.nodes + (p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((1.0,),))),),
        target=((2, 0),),
    )


def test_sequential_fit_uses_fitted_parent_and_retains_parameter_chain():
    base = two_stage()
    graph = p.sample_parameterized_xgboost_population_graph(
        base,
        ((1, prior(16)), (2, prior(16, 1))),
        population="batch-refit-reference",
        seed=47,
        task_id=59,
        **streams(),
    )
    left, right = graph.parameter_samples
    assert left[1].final_rng == right[1].initial_rng
    first, second = graph.fits
    expected = p.evaluate_xgboost_vector(
        first.realization.function, np.asarray(first.realization.inputs)
    )
    np.testing.assert_allclose(second.realization.inputs, expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="binding|plan"):
        replace(graph, parameter_samples=((1, right[1]), (2, left[1])))
    assert p.recipe_from_dict(asdict(graph)) == graph


def test_second_fit_failure_rolls_back_parameter_target_backend(monkeypatch: pytest.MonkeyPatch):
    backend = importlib.import_module("xgboost")
    original = backend.train
    calls = 0

    def fail_second(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second native fit failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "train", fail_second)
    injected = streams()
    before = [
        json.dumps(r.bit_generator.state)
        for r in (injected["parameter_rng"], injected["target_rng"], injected["backend_rng"])
    ]
    with pytest.raises(RuntimeError, match="second native"):
        p.sample_parameterized_xgboost_population_graph(
            two_stage(),
            ((1, prior(16)), (2, prior(16, 1))),
            population="batch-refit-reference",
            seed=47,
            task_id=59,
            **injected,
        )
    assert calls == 2
    assert [
        json.dumps(r.bit_generator.state)
        for r in (injected["parameter_rng"], injected["target_rng"], injected["backend_rng"])
    ] == before


def test_raw_sample_bindings_and_limits_precede_rng_restore(monkeypatch: pytest.MonkeyPatch):
    graph = p.sample_parameterized_xgboost_population_graph(
        gp_root_recipe("functional").base,
        ((1, prior(8)),),
        population="support-only",
        seed=47,
        task_id=59,
        **streams(),
    )
    from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("restored before metadata rejection")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    raw = asdict(graph)
    raw["parameter_samples"][0][1]["plan"]["rows"] = 7
    with pytest.raises(ValueError, match="binding|plan"):
        p.recipe_from_dict(raw)
    with pytest.raises(ValueError, match="limit|cap"):
        p.recipe_from_dict(asdict(graph), limits=p.CausalLimits(parameters=1))


def test_combined_parameter_and_fit_budget_rejects_before_sampling(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib import sampled_population_xgboost as sampled
    from r0.modules.priors.lib.xgboost_population_graph import admit_xgboost_population_graph

    base = gp_root_recipe("functional").base
    selected = prior(8)
    cap = p.CausalLimits(working_bytes=18 * 1024**2)
    selected.admit(cap)
    assert isinstance(selected.base, p.PopulationXGBoostPlan)
    admit_xgboost_population_graph(
        base,
        ((1, replace(selected.base, depth=4, estimators=4)),),
        "support-only",
        47,
        59,
        cap,
        p.RawDrawLimits(),
    )

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("sampling reached before aggregate admission")

    monkeypatch.setattr(sampled, "sample_xgboost_plan", forbidden)
    injected = streams()
    before = [
        json.dumps(r.bit_generator.state)
        for r in (injected["parameter_rng"], injected["target_rng"], injected["backend_rng"])
    ]
    with pytest.raises(ValueError, match="aggregate"):
        p.sample_parameterized_xgboost_population_graph(
            base,
            ((1, selected),),
            population="support-only",
            seed=47,
            task_id=59,
            limits=cap,
            **injected,
        )
    assert [
        json.dumps(r.bit_generator.state)
        for r in (injected["parameter_rng"], injected["target_rng"], injected["backend_rng"])
    ] == before


def test_raw_parameter_chain_rejects_before_restore(monkeypatch: pytest.MonkeyPatch):
    graph = p.sample_parameterized_xgboost_population_graph(
        two_stage(),
        ((1, prior(16)), (2, prior(16, 1))),
        population="batch-refit-reference",
        seed=47,
        task_id=59,
        **streams(),
    )
    raw = asdict(graph)
    raw["parameter_samples"][1][1]["initial_rng"] = raw["parameter_samples"][0][1]["initial_rng"]
    from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("restored before broken stream chain rejection")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="stream chain"):
        p.recipe_from_dict(raw)

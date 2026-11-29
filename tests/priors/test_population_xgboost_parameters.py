"""Actual-population parameter laws retain row counts and replay custody."""

import importlib
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


def population_prior(rows: int) -> p.XGBoostParameterPrior:
    return p.XGBoostParameterPrior(
        p.PopulationXGBoostPlan(rows=rows, input_width=2, output_width=2),
        version="population-xgboost-parameter-prior-v1",
    )


@pytest.mark.parametrize("rows", [1, 8, 16, 31, 32, 1024])
@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_actual_rows_and_source_draws_survive_json(rows: int, engine: Any):
    prior = population_prior(rows)
    rng = np.random.Generator(engine(29))
    oracle = np.random.Generator(engine(29))
    expected = np.minimum(4, [2, 1] + np.floor(oracle.exponential(2, size=2))).astype(int)
    sample = p.sample_xgboost_plan(prior, rng=rng)
    assert type(sample.plan) is p.PopulationXGBoostPlan
    assert sample.plan.rows == rows
    assert (sample.plan.depth, sample.plan.estimators) == tuple(expected)
    assert sample.version == "sampled-population-xgboost-plan-v1"
    assert p.sampled_xgboost_plan_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
    from r0.modules.priors.lib.generator_snapshot import snapshot_generator

    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert sample.final_rng == snapshot_generator(oracle)


def test_population_parameters_drive_unpadded_actual_fit():
    sample = p.sample_xgboost_plan(population_prior(8), rng=np.random.default_rng(11))
    assert isinstance(sample.plan, p.PopulationXGBoostPlan)
    x = np.array([[i, (-1.0) ** i] for i in range(8)], dtype=np.float64)
    fit = p.fit_population_xgboost(
        sample.plan,
        inputs=x,
        population="support-only",
        target_rng=np.random.default_rng(7),
        backend_rng=np.random.default_rng(13),
    )
    np.testing.assert_array_equal(fit.inputs, x)
    y = np.random.default_rng(7).standard_normal((8, 2))
    np.testing.assert_array_equal(fit.targets, y)
    seed = int(np.random.default_rng(13).integers(0, 2**31, size=1)[0])
    backend = importlib.import_module("xgboost")
    model = backend.train(
        sample.plan.backend_parameters(seed),
        backend.DMatrix(x, label=y),
        num_boost_round=sample.plan.estimators,
    )
    assert fit.model_json == bytes(model.save_raw(raw_format="json")).decode("ascii")
    assert p.population_xgboost_fit_from_dict(asdict(fit)) == fit


def test_population_parameter_versions_and_draw_tampering_reject():
    prior = population_prior(32)
    with pytest.raises(ValueError, match="prior"):
        replace(prior, version="xgboost-parameter-prior-v1")
    with pytest.raises(ValueError, match="prior"):
        replace(prior, base=p.XGBoostFitPlan(rows=32, input_width=2, output_width=2))
    sample = p.sample_xgboost_plan(prior, rng=np.random.default_rng(1))
    with pytest.raises(ValueError, match="record"):
        replace(sample, version="sampled-xgboost-plan-v1")
    with pytest.raises(ValueError, match="replay"):
        replace(sample, plan=replace(sample.plan, rows=31))
    raw = asdict(sample)
    raw["plan"]["version"] = "independent-xgboost-hist-fit-plan-v1"
    with pytest.raises(ValueError, match="population"):
        p.sampled_xgboost_plan_from_dict(raw)


def test_population_parameter_admission_precedes_rng_restore(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot

    prior = population_prior(8)
    rng = np.random.default_rng(9)
    before = json.dumps(rng.bit_generator.state)
    with pytest.raises(ValueError, match="limit|cap"):
        p.sample_xgboost_plan(prior, rng=rng, limits=p.CausalLimits(parameters=1))
    assert json.dumps(rng.bit_generator.state) == before
    sample = p.sample_xgboost_plan(prior, rng=rng)

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("snapshot restored before admission")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="limit|cap"):
        p.sampled_xgboost_plan_from_dict(asdict(sample), limits=p.CausalLimits(parameters=1))


def test_independent_graph_rejects_population_prior_without_stream_consumption():
    from gp_root_fixture import gp_root_recipe

    base = gp_root_recipe("functional").base
    streams = {
        name: np.random.default_rng(i)
        for i, name in enumerate(("parameter_rng", "input_rng", "target_rng", "backend_rng"))
    }
    before = [json.dumps(r.bit_generator.state) for r in streams.values()]
    prior = replace(
        population_prior(32), base=p.PopulationXGBoostPlan(rows=32, input_width=2, output_width=1)
    )
    assert isinstance(base, p.FunctionalCausalRecipe)
    with pytest.raises(ValueError, match="prior"):
        p.sample_parameterized_xgboost_graph(base, ((1, prior),), **streams)
    assert [json.dumps(r.bit_generator.state) for r in streams.values()] == before


def test_population_extension_retains_uncapped_draws_and_independent_minimum():
    prior = replace(
        population_prior(1),
        depth_rate=0.01,
        count_rate=0.02,
        depth_cap=6,
        count_cap=8,
        profile="r0-capped-exponential-xgboost-v1",
    )
    sample = p.sample_xgboost_plan(prior, rng=np.random.default_rng(7))
    assert (sample.plan.depth, sample.plan.estimators, sample.plan.rows) == (6, 8, 1)
    assert sample.raw[0].values[0] > 4
    assert sample.raw[1].values[0] > 7
    assert p.sampled_xgboost_plan_from_dict(asdict(sample)) == sample
    with pytest.raises(ValueError, match="bounds"):
        p.XGBoostFitPlan(rows=31)

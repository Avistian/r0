"""Opt-in carriers and backend row envelopes preserve old admission and frozen replay."""

import importlib
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("rows", [20_001, 40_000, 60_000])
def test_large_shape_requires_explicit_carrier_version(rows: int):
    options = p.TabICLShapeOptions(max_seq_len=rows, min_features=2, max_features=2)
    address = p.TabICLAddressing(0).address(2, episode_seed=33)
    original = p.sample_tabicl_shape(options, address)
    with pytest.raises(ValueError, match="invalid sizes"):
        original.carrier_task()
    extended = p.sample_tabicl_shape(
        replace(options, version="tabicl-9530bd6-shape-large-rows-v1"), address
    )
    assert p.tabicl_shape_from_dict(asdict(extended)) == extended
    assert extended.sequence == original.sequence
    assert extended.subgroup == original.subgroup
    carrier = extended.carrier_task()
    assert carrier.rows == rows
    assert carrier.version == "tabicl-large-row-carrier-v1"
    assert p.recipe_from_dict(asdict(carrier)) == carrier
    with pytest.raises(ValueError, match="enclosing"):
        p.generate_task(carrier, seed=33, task_id=2)
    with pytest.raises(ValueError, match="invalid sizes"):
        replace(carrier, rows=60001)


def test_old_small_shape_and_opt_in_preserve_rng_draws():
    options = p.TabICLShapeOptions(max_seq_len=32, min_features=2, max_features=4)
    address = p.TabICLAddressing(0).address(2, episode_seed=33)
    old = p.sample_tabicl_shape(options, address)
    new = p.sample_tabicl_shape(
        replace(options, version="tabicl-9530bd6-shape-large-rows-v1"), address
    )
    assert old.sequence == new.sequence
    assert old.subgroup == new.subgroup
    assert old.carrier_task().version == "linear-v1"
    assert p.LinearRecipe(rows=20000).version == "linear-v1"


def test_versioned_population_backend_admits_actual_rows_and_frozen_replay(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="1..1024"):
        p.PopulationXGBoostPlan(rows=1100)
    plan = p.PopulationXGBoostPlan(
        rows=1100,
        input_width=1,
        output_width=1,
        estimators=1,
        depth=2,
        version="population-xgboost-hist-large-rows-v1",
    )
    assert plan.independent_budget_plan().rows == 1100
    assert plan.raw_specs()[0].shape == (1100, 1)
    x = np.arange(1100, dtype=np.float64).reshape(-1, 1) / 1100
    fit = p.fit_population_xgboost(
        plan,
        inputs=x,
        population="batch-refit-reference",
        target_rng=np.random.default_rng(7),
        backend_rng=np.random.default_rng(11),
    )
    np.testing.assert_array_equal(fit.inputs, x)
    np.testing.assert_array_equal(fit.targets, np.random.default_rng(7).standard_normal((1100, 1)))
    assert np.isfinite(p.evaluate_xgboost_vector(fit.function, x)).all()

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("frozen replay must not train")

    monkeypatch.setattr(importlib.import_module("xgboost"), "train", fail)
    assert p.population_xgboost_fit_from_dict(asdict(fit)) == fit
    with pytest.raises(ValueError, match="1..60000"):
        replace(plan, rows=60001)


def test_large_population_budget_refuses_before_owned_rng_changes():
    plan = p.PopulationXGBoostPlan(
        rows=60000,
        input_width=1,
        output_width=1,
        estimators=1,
        depth=2,
        version="population-xgboost-hist-large-rows-v1",
    )
    targets, backend = np.random.default_rng(7), np.random.default_rng(11)
    before = (targets.bit_generator.state, backend.bit_generator.state)
    with pytest.raises(ValueError, match="limit"):
        p.fit_population_xgboost(
            plan,
            inputs=np.zeros((60000, 1)),
            population="batch-refit-reference",
            target_rng=targets,
            backend_rng=backend,
            limits=p.CausalLimits(working_bytes=1024),
        )
    assert (targets.bit_generator.state, backend.bit_generator.state) == before

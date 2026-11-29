"""Exclusive integer bounds preserve raw draws and correct preflight extrema."""

import copy
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.MT19937, np.random.Philox])
def test_exclusive_depth_matches_numpy_and_exact_rng_replay(
    engine: type[np.random.BitGenerator],
) -> None:
    law = p.FittedParameterLaw(kind="integer-uniform-exclusive", low=1, high=26)
    assert law.extrema == (1, 25)
    base = p.FittedTreePlan(version="tabforest-sqrt-fitted-tree-plan-v1", rows=32, splitter="best")
    prior = p.FittedTreeParameterPrior(base=base, laws=(("depth", law),))
    rng = np.random.Generator(engine(29))
    oracle = copy.deepcopy(rng)
    sample = p.sample_fitted_tree_plan(prior, rng=rng)
    assert sample.plan.depth == 1 + int(oracle.integers(25))
    assert dict(sample.raw[0].parameters)["high"] == 25
    np.testing.assert_array_equal(rng.random(16), oracle.random(16))
    assert {v.depth for v in prior.options()} == {1, 25}
    assert p.sampled_fitted_plan_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
    with pytest.raises(ValueError, match="replay"):
        replace(sample, plan=replace(sample.plan, depth=25 if sample.plan.depth != 25 else 1))


@pytest.mark.parametrize(("low", "high"), [(2, 2), (3, 2), (1.0, 3), (True, 3)])
def test_exclusive_interval_requires_nonempty_exact_integer_support(
    low: int | float, high: int
) -> None:
    with pytest.raises(ValueError, match="interval|finite"):
        p.FittedParameterLaw(kind="integer-uniform-exclusive", low=low, high=high)


def test_exclusive_singleton_and_inclusive_legacy_draws() -> None:
    for kind, high in (("integer-uniform-exclusive", 2), ("integer-uniform", 1)):
        prior = p.FittedTreeParameterPrior(
            laws=(("depth", p.FittedParameterLaw(kind=kind, low=1, high=high)),)
        )
        rng = np.random.default_rng(29)
        oracle = copy.deepcopy(rng)
        sample = p.sample_fitted_tree_plan(prior, rng=rng)
        assert sample.plan.depth == 1
        oracle.integers(1)
        np.testing.assert_array_equal(rng.random(8), oracle.random(8))


@pytest.mark.parametrize(
    ("name", "low", "high"), [("rows", 32, 1025), ("classes", 2, 101), ("estimators", 1, 33)]
)
def test_exclusive_upper_endpoint_is_not_a_possible_plan(name: str, low: int, high: int) -> None:
    prior = p.FittedTreeParameterPrior(
        base=p.FittedTreePlan(family="rf", task="classification", classes=2, depth=1),
        laws=((name, p.FittedParameterLaw(kind="integer-uniform-exclusive", low=low, high=high)),),
    )
    assert {getattr(plan, name) for plan in prior.options()} == {low, high - 1}

"""Support order-statistic class boundaries differ from interpolated quantiles."""

import math
from dataclasses import asdict

import numpy as np

from r0.modules import priors as p


def test_rank_thresholds_are_literal_support_order_statistics():
    values = np.array([30.0, 0.0, 20.0, 10.0])
    fit = p.fit_class_frequencies(
        p.SupportRankClassPrior((1.0, 1.0, 1.0)), values, rng=np.random.default_rng(42)
    )
    expected = [
        sorted(values)[max(0, math.ceil(4 * sum(fit.probabilities[:i])) - 1)] for i in (1, 2)
    ]
    assert list(fit.thresholds) == expected
    assert p.class_frequency_fit_from_dict(asdict(fit)) == fit
    linear = p.fit_class_frequencies(
        p.ClassFrequencyPrior((1.0, 1.0, 1.0)), values, rng=np.random.default_rng(42)
    )
    assert linear.thresholds != fit.thresholds
    prefix = p.apply_class_frequencies(fit, np.array([-10.0, 0.0, 15.0]))
    extended = p.apply_class_frequencies(fit, np.array([-10.0, 0.0, 15.0, 999.0]))
    np.testing.assert_array_equal(prefix, extended[:3])


def test_rank_fit_rejects_population_scope_and_preserves_constant_support():
    import pytest

    prior = p.SupportRankClassPrior((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="fit policy"):
        p.ClassFrequencyRecipe(p.LinearRecipe(), prior, population="population")
    fit = p.fit_class_frequencies(prior, np.ones(4), rng=np.random.default_rng(42))
    assert fit.thresholds == (1.0, 1.0)
    assert tuple(p.apply_class_frequencies(fit, np.array([0.0, 1.0, 2.0]))) == (0, 2, 2)
    changed = asdict(fit)
    changed["version"] = "dirichlet-quantile-class-fit-r0-v1"
    with pytest.raises(ValueError, match="replay differs"):
        p.class_frequency_fit_from_dict(changed)

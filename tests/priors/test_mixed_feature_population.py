"""Independent feature-law checks for standalone direct-generator inputs."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules import priors as p


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
@pytest.mark.parametrize("probabilities", ["uniform", "dirichlet-r0"])
def test_mixed_inputs_match_independent_cdf_and_multinomial_oracle(
    engine: type[np.random.BitGenerator], probabilities: str
) -> None:
    rng = np.random.Generator(engine(12))
    expected = np.random.Generator(engine(12))
    plan = p.MixedFeaturePlan(
        categorical_fraction=(0.2, 0.8),
        gaussian_mean=1.5,
        gaussian_scale=0.7,
        geometric_probability=0.3,
        probabilities=probabilities,
        concentration=0.8,
    )
    result = p.sample_mixed_features(plan, rows=24, features=5, rng=rng)
    count = int(np.floor(expected.uniform(0.2, 0.8) * 6))
    chosen = set(map(int, expected.permutation(5)[:count]))
    columns: list[NDArray[np.float64]] = []
    cardinalities: list[int] = []
    for column in range(5):
        if column not in chosen:
            columns.append(1.5 + 0.7 * expected.normal(size=24))
            cardinalities.append(0)
        else:
            # Independent discrete CDF lookup rather than the sampler's inverse-log formula.
            u = expected.random()
            classes = int(np.searchsorted(1 - 0.7 ** np.arange(1, 101), u, side="right")) + 1
            weights = (
                expected.gamma(0.8, size=classes)
                if probabilities == "dirichlet-r0"
                else np.ones(classes)
            )
            columns.append(
                expected.choice(classes, size=24, p=weights / weights.sum()).astype(float)
            )
            cardinalities.append(classes)
    np.testing.assert_array_equal(result.inputs, np.column_stack(columns))
    assert result.cardinalities == tuple(cardinalities)
    assert (
        result.final_rng.restore().bit_generator.state.keys() == expected.bit_generator.state.keys()
    )
    # A subsequent random draw checks complete engine advancement, including MT's array state.
    np.testing.assert_array_equal(rng.random(20), expected.random(20))
    assert all("target" not in r.role and "backend" not in r.role for r in result.raw_draws)
    assert p.mixed_feature_population_from_dict(json.loads(json.dumps(asdict(result)))) == result


def test_caps_reject_without_retry_or_advancing_rng() -> None:
    rng = np.random.default_rng(4)
    before = json.dumps(rng.bit_generator.state)
    plan = p.MixedFeaturePlan(
        categorical_fraction=(0.5, 0.5), geometric_probability=0.01, maximum_cardinality=1
    )
    with pytest.raises(ValueError, match="cap"):
        p.sample_mixed_features(plan, rows=16, features=2, rng=rng)
    assert json.dumps(rng.bit_generator.state) == before
    with pytest.raises(ValueError, match="limit"):
        p.sample_mixed_features(
            p.MixedFeaturePlan(),
            rows=20000,
            features=256,
            rng=rng,
            limits=p.CausalLimits(parameters=1000),
        )
    assert json.dumps(rng.bit_generator.state) == before


def test_numeric_only_and_single_category_are_not_clipped_or_padded() -> None:
    numeric = p.sample_mixed_features(
        p.MixedFeaturePlan(categorical_fraction=(0.0, 0.0)),
        rows=16,
        features=3,
        rng=np.random.default_rng(2),
    )
    assert numeric.cardinalities == (0, 0, 0)
    assert all(r.distribution != "choice" for r in numeric.raw_draws)
    categorical = p.sample_mixed_features(
        p.MixedFeaturePlan(categorical_fraction=(0.75, 0.75), geometric_probability=1),
        rows=16,
        features=3,
        rng=np.random.default_rng(2),
    )
    assert categorical.cardinalities == (1, 1, 1)
    np.testing.assert_array_equal(categorical.inputs, np.zeros((16, 3)))
    raw = json.loads(json.dumps(asdict(categorical)))
    raw["inputs"][0][0] = 1
    with pytest.raises(ValueError, match="custody"):
        p.mixed_feature_population_from_dict(raw)

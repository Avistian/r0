"""Exact normalization keeps the established Decimal oracle across float regimes."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

from r0.modules import priors as p


def decimal_normalized(
    values: tuple[float, ...], noise: tuple[float, ...], scale: float, epsilon: float
) -> tuple[float, ...]:
    # Independent prior arithmetic, retained unchanged as the correctness oracle.
    with localcontext() as context:
        context.prec = 2 * (309 + 1074) + 2
        context.Emin, context.Emax = -999999, 999999
        coefficient = Decimal.from_float(scale)
        exact = tuple(
            Decimal.from_float(v) + coefficient * Decimal.from_float(z)
            for v, z in zip(values, noise, strict=True)
        )
        floor = Decimal.from_float(epsilon)
        largest = max(floor, *(abs(v) for v in exact))
        if largest == 0:
            return (0.0,) * len(exact)
        scaled = tuple(float(v / largest) for v in exact)
        denominator = float(floor / largest) + math.hypot(*scaled)
        return tuple(v / denominator for v in scaled)


@pytest.mark.parametrize(
    ("scale", "epsilon"), [(0.0, 0.0), (1e-6, 1e-6), (1e308, 0.0), (5e-324, 1e308)]
)
def test_normalized_weights_match_exact_decimal_across_exponents(
    scale: float, epsilon: float
) -> None:
    rng = np.random.default_rng(20261211)
    ordinary = [float(v) for v in rng.normal(size=16)]
    extremes = [0.0, -0.0, 5e-324, -5e-324, 1e-308, -1e-308, 1e308, -1e308]
    for _ in range(12):
        values = tuple(
            ordinary
            + extremes
            + [
                math.ldexp(float(rng.uniform(-1, 1)), int(rng.integers(-1073, 1024)))
                for _ in range(8)
            ]
        )
        noise = tuple(reversed(values))
        weights = p.NormalizedWeights(p.GaussianWeights((values,)), (noise,), scale, epsilon)
        actual = weights.materialize()[0]
        expected = decimal_normalized(values, noise, scale, epsilon)
        assert tuple(v.hex() for v in actual) == tuple(v.hex() for v in expected)


def test_exact_normalization_keeps_cancellation_and_term_admission() -> None:
    values = (1e308, 1e308, 5e-324, -0.0)
    noise = (-1e308, math.nextafter(-1e308, 0.0), -5e-324, -0.0)
    weights = p.NormalizedWeights(p.GaussianWeights((values,)), (noise,), 1.0, 0.0)
    assert tuple(v.hex() for v in weights.materialize()[0]) == tuple(
        v.hex() for v in decimal_normalized(values, noise, 1.0, 0.0)
    )
    limited = p.NormalizedWeights(p.GaussianWeights((values,)), (noise,), exact_terms_limit=3)
    with pytest.raises(ValueError, match="term limit"):
        limited.materialize()


@pytest.mark.parametrize("scale", [0.0, -0.0, 1.0])
@pytest.mark.parametrize("noise", [0.0, -0.0])
def test_exact_normalization_preserves_signed_zero(scale: float, noise: float) -> None:
    values, jitter = (-0.0, 1.0), (noise, 0.0)
    weights = p.NormalizedWeights(p.GaussianWeights((values,)), (jitter,), scale, -0.0)
    assert tuple(v.hex() for v in weights.materialize()[0]) == tuple(
        v.hex() for v in decimal_normalized(values, jitter, scale, -0.0)
    )


def test_transformed_matrix_preserves_nonfinite_output_rejection() -> None:
    weights = p.TransformedWeights(jitter=((1e308,),), jitter_scale=1e308)
    with pytest.raises(ValueError, match="nonfinite matrix stage output"):
        weights.materialize()


def test_exact_normalization_preserves_ambient_rounding_signed_zero() -> None:
    from decimal import ROUND_FLOOR

    weights = p.NormalizedWeights(p.GaussianWeights(((1.0, 1.0),)), ((-1.0, 0.0),), 1.0, 1.0)
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        result = weights.materialize()[0]
    assert tuple(value.hex() for value in result) == ("-0x0.0p+0", "0x1.0000000000000p-1")


def test_exact_normalization_preserves_ambient_decimal_traps() -> None:
    from decimal import Inexact

    weights = p.NormalizedWeights(p.GaussianWeights(((1.0, 3.0),)), ((0.0, 0.0),), 0.0, 1.0)
    with localcontext() as context:
        context.traps[Inexact] = True
        with pytest.raises(Inexact):
            weights.materialize()

"""Public categorical choices retain the exact Fraction law without rational scans."""

import cProfile
import json
import math
from abc import ABCMeta
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import accumulate
from typing import cast

import numpy as np
import pytest

from r0.modules import priors as p


def fraction_choice(weights: tuple[float, ...], unit: float) -> int:
    cumulative = tuple(accumulate(Fraction(weight) for weight in weights))
    threshold = Fraction(unit) * cumulative[-1]
    return next(i for i, boundary in enumerate(cumulative) if threshold < boundary)


def preference(weights: tuple[float, ...]) -> p.CategoricalPreference:
    request = p.CategoricalParameter("cat_mode", tuple(str(i) for i in range(len(weights))))
    raw = {
        "preferences": [
            {
                "request": asdict(request),
                "mode": "meta",
                "weights": {
                    "draws": weights,
                    "concentration": 1.0,
                    "version": "dirichlet-catalog-weights-v1",
                },
            }
        ],
        "draws": [asdict(p.CategoricalDraw(request, 0, 0.0, 0, "0"))],
        "version": "categorical-preferences-v2",
        "policy": "dirichlet-catalog-v1/[1.0,1.0]",
    }
    return p.categorical_preferences_from_dict(raw).preferences[0]


def units(weights: tuple[float, ...]) -> tuple[float, ...]:
    cumulative = tuple(accumulate(Fraction(weight) for weight in weights))
    boundaries = [float(boundary / cumulative[-1]) for boundary in cumulative]
    values = [0, -0.0, 5e-324, 0.125, 0.5, math.nextafter(1.0, 0.0)]
    for value in boundaries:
        values.extend((math.nextafter(value, 0.0), value, math.nextafter(value, 1.0)))
    return tuple(value for value in values if 0 <= value < 1)


@pytest.mark.parametrize(
    "weights",
    [
        (1.0,),
        (1.0, 1.0),
        (1.0, 1.0, 2.0),
        (5e-324, 5e-324, 5e-324),
        (1.0, 5e-324, 1.0),
        (5e-324, 1e300, 5e-324),
        (1e300, 5e-324, 1e300),
        tuple(math.ldexp(1.0, -i * 4) for i in range(256)),
        tuple(math.ldexp(1.0 + (i % 7) / 8, (i * 31) % 2040 - 1074) for i in range(64)),
    ],
)
def test_public_choices_and_archived_records_match_fraction_oracle(
    weights: tuple[float, ...],
) -> None:
    pref = preference(weights)
    draws: list[p.CategoricalDraw] = []
    for unit in units(weights):
        expected = fraction_choice(weights, unit)
        assert pref.choose(unit) == expected
        draws.append(p.CategoricalDraw(pref.request, 0, unit, expected, str(expected)))
    record = p.CategoricalPreferences(
        preferences=(pref,),
        draws=tuple(draws),
        version="categorical-preferences-v2",
        policy="dirichlet-catalog-v1/[1.0,1.0]",
    )
    assert p.categorical_preferences_from_dict(json.loads(json.dumps(asdict(record)))) == record
    if len(weights) > 1:
        draw = draws[-1]
        wrong = (draw.index + 1) % len(weights)
        with pytest.raises(ValueError, match="violates its probability law"):
            replace(record, draws=(*draws[:-1], replace(draw, index=wrong, value=str(wrong))))


def test_polynomial_zero_mass_bins_preserve_fraction_choices() -> None:
    sampler = p.CategoricalSampler(np.random.default_rng(42))
    request = p.CategoricalParameter("zero-bins", ("a", "b", "c", "d"))
    sampler.categorical(request)
    original = sampler.freeze().preferences[0]
    assert isinstance(original.weights, p.PolynomialWeightVector)
    for draws in ((-1e9, 0.0, -1e9, 0.0), (0.0, -1e9, 0.0, -1e9)):
        weights = replace(original.weights, draws=draws, permutation=())
        pref = replace(original, weights=weights)
        masses = weights.values()
        assert 0.0 in masses
        for unit in units(masses):
            assert pref.choose(unit) == fraction_choice(masses, unit)
            assert masses[pref.choose(unit)] > 0


@pytest.mark.parametrize("unit", [True, -1, 1, 1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_units_keep_public_error(unit: float) -> None:
    with pytest.raises(ValueError, match=r"^categorical unit draw must be in \[0,1\)$"):
        preference((1.0, 2.0)).choose(unit)


def test_repeated_record_validation_does_not_construct_fractions() -> None:
    rng = np.random.default_rng(42)
    sampler = p.CategoricalSampler(rng)
    request = p.CategoricalParameter("shared", ("a", "b", "c", "d"))
    for _ in range(128):
        sampler.categorical(request)
    rng_before = json.dumps(rng.bit_generator.state, sort_keys=True)
    profile = cProfile.Profile()
    with profile:
        record = sampler.freeze()
    calls = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str) and stat.code.co_filename.endswith("/fractions.py")
    )
    assert calls == 0
    assert json.dumps(rng.bit_generator.state, sort_keys=True) == rng_before
    replay = p.CategoricalSampler(np.random.default_rng(42))
    for draw in record.draws:
        assert replay.categorical(draw.request) == draw
    assert replay.freeze() == record


def test_legacy_nonbinary_numeric_objects_keep_fraction_fallback() -> None:
    class NumericType(ABCMeta):
        __hash__ = type.__hash__

        def __eq__(cls, other: object) -> bool:
            return other is float

    class NumericFraction(Fraction, metaclass=NumericType):
        pass

    weights = (cast(float, NumericFraction(1, 3)), 0.5)
    pref = preference(weights)
    for unit in (0.0, 0.39, 0.4, 0.5, cast(float, NumericFraction(2, 5))):
        assert pref.choose(unit) == fraction_choice(weights, unit)
    unit = cast(float, NumericFraction(2, 5))
    assert preference((1.0, 2.0)).choose(unit) == fraction_choice((1.0, 2.0), unit)

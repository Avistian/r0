"""Finite matrix validation checks every value with bounded workspace."""

import cProfile
import math
from typing import Any

import pytest

from r0.modules import priors as p


class FloatSubclass(float):
    pass


def test_float_matrix_checks_each_value_without_python_scalar_callbacks() -> None:
    values = tuple(tuple(float(i + j) for j in range(64)) for i in range(64))
    profile = cProfile.Profile()
    with profile:
        weights = p.GaussianWeights(values)
    assert weights.draws is values
    assert weights.shape == (64, 64)
    callbacks = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str) and stat.code.co_name == "finite_number"
    )
    assert callbacks < 2048


@pytest.mark.parametrize(
    "values",
    [
        (),
        ((),),
        ((1.0,), ()),
        ((1.0,), (1.0, 2.0)),
        [[1.0]],
        ([1.0],),
        ((True,),),
        ((FloatSubclass(1.0),),),
        ((10**10000,),),
        ((math.nan,),),
        ((math.inf,),),
        ((-math.inf,),),
        ((0.0,) * 63 + (math.nan,),),
        ((0.0,) * 63 + (True,),),
        ((0.0,) * 4,) * 7 + ((0.0,) * 3,),
        ((0.0,) * 4,) * 7 + ([0.0] * 4,),
        ((0.0,) * 4,) * 7 + ((0.0, 0.0, 0.0, math.inf),),
    ],
    ids=[
        "empty",
        "empty-row",
        "later-empty-row",
        "ragged",
        "list",
        "list-row",
        "boolean",
        "float-subclass",
        "huge-int",
        "nan",
        "inf",
        "negative-inf",
        "late-nan",
        "late-bool",
        "short-final-matrix-row",
        "list-final-matrix-row",
        "infinite-final-matrix-cell",
    ],
)
def test_matrix_validation_rejects_all_original_invalid_types_and_values(values: Any) -> None:
    with pytest.raises(ValueError, match="nonempty finite rectangular tuple matrices"):
        p.GaussianWeights(values)


def test_matrix_validation_preserves_mixed_integer_float_rows() -> None:
    values = ((1, -0.0, 5e-324, 1e308), (2, 0.0, -5e-324, -1e308))
    weights = p.GaussianWeights(values)
    assert weights.draws == values
    assert weights.shape == (2, 4)


def test_matrix_validation_checks_every_float_position() -> None:
    for position in range(64):
        values = tuple(
            tuple(math.nan if 8 * i + j == position else 1.0 for j in range(8)) for i in range(8)
        )
        with pytest.raises(ValueError, match="nonempty finite rectangular tuple matrices"):
            p.GaussianWeights(values)

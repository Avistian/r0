"""Exact builtin float rows compare in C after checking every primitive type."""

from itertools import repeat
from math import isfinite
from operator import eq, is_
from typing import Any


def numeric_row_equal(left: tuple[Any, ...], right: tuple[Any, ...] | list[Any]) -> bool | None:
    """Return None for the original recursive path, including unusual primitives.

    Callers retain container/type/length checks. Finite expected floats avoid
    Python container equality's identity shortcut for an aliased NaN. No array
    conversion, tolerance, cached verdict or reduced replay is involved.
    """
    if len(left) < 8 or type(left[0]) is not float:
        return None
    if not all(map(is_, map(type, left), repeat(float))) or not all(
        map(is_, map(type, right), repeat(float))
    ):
        return None
    if not all(map(isfinite, left)):
        return None
    # Do not allocate a row-sized temporary tuple for JSON-list input.
    return left == right if type(right) is tuple else all(map(eq, left, right))

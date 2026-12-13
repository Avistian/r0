"""Finite immutable matrix geometry shared by construction records."""

import math
from itertools import chain, repeat
from operator import is_

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.float_matrix import float_matrix_width

type Matrix = tuple[tuple[float, ...], ...]


def matrix_shape(values: Matrix) -> tuple[int, int]:
    if type(values) is tuple and (width := float_matrix_width(values)):
        if not all(map(math.isfinite, chain.from_iterable(values))):
            raise ValueError("weight factors must be nonempty finite rectangular tuple matrices")
        return len(values), width
    if (
        type(values) is not tuple
        or not values
        or any(type(row) is not tuple or not row for row in values)
        or any(len(row) != len(values[0]) for row in values)
    ):
        raise ValueError("weight factors must be nonempty finite rectangular tuple matrices")
    for row in values:
        # Exact builtin floats need no conversion or overflow exception handling.
        # Keep both scans lazy and O(1) in workspace. All other types retain the
        # scalar validator, including integers, subclasses and malformed values.
        if len(row) >= 8 and all(map(is_, map(type, row), repeat(float))):
            valid = all(map(math.isfinite, row))
        else:
            valid = all(map(finite_number, row))
        if not valid:
            raise ValueError("weight factors must be nonempty finite rectangular tuple matrices")
    return len(values), len(values[0])

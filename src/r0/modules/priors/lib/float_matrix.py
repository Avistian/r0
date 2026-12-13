"""Recognize complete rectangular rows of exact builtin floats without coercion."""

from itertools import chain, repeat
from operator import eq, is_
from sys import maxsize
from typing import Any, cast


def float_matrix_width(rows: tuple[Any, ...] | list[Any], max_cells: int = maxsize) -> int:
    """Return a positive width only for a proven, fully bounded numeric matrix.

    Consider only builtin tuples of tuples or lists of lists. Prove row types
    before calling len and prove shape and budget before touching cell values.
    All other inputs require the existing scalar walk and its first error.
    """
    kind = type(rows)
    if kind is not tuple and kind is not list:
        return 0
    count = len(rows)
    if count < 8 or type(rows[0]) is not kind:
        return 0
    width = len(cast(list[Any] | tuple[Any, ...], rows[0]))
    if not width or width * count > max_cells:
        return 0
    if not all(map(is_, map(type, rows), repeat(kind))):
        return 0
    if not all(map(eq, map(len, rows), repeat(width))):
        return 0
    cells = chain.from_iterable(rows)
    return width if all(map(is_, map(type, cells), repeat(float))) else 0

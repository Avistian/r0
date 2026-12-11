"""Type-exact comparison of admitted frozen provenance without serialized copies."""

from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, cast

from r0.modules.priors.lib.numeric_row_equality import numeric_row_equal


def exact_frozen_equal(expected: Any, actual: Any) -> bool:
    """Python numeric equality alone cannot bind a strict archived construction."""
    if type(expected) is not type(actual):
        return False
    if type(expected) in (str, int, float, bool, type(None)):
        return expected == actual
    if type(expected) is tuple:
        if TYPE_CHECKING:
            left = cast(tuple[Any, ...], expected)
            right = cast(tuple[Any, ...], actual)
        else:
            left, right = expected, actual
        if len(left) != len(right):
            return False
        numeric = numeric_row_equal(left, right)
        if numeric is not None:
            return numeric
        return all(exact_frozen_equal(a, b) for a, b in zip(left, right, strict=True))
    if is_dataclass(expected) and not isinstance(expected, type):
        return all(
            exact_frozen_equal(getattr(expected, field.name), getattr(actual, field.name))
            for field in fields(expected)
        )
    return expected == actual

"""Bounded metadata memo lifetime for one synchronous graph construction/replay."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any

RecordCosts = dict[int, tuple[Any, int, int, int, int]]
record_costs: ContextVar[RecordCosts | None] = ContextVar("record_costs", default=None)


def scoped_record_costs[**P, T](function: Callable[P, T]) -> Callable[P, T]:
    """Share immutable costs in nested calls; drop all references on exit/error."""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        if record_costs.get() is not None:
            return function(*args, **kwargs)
        token = record_costs.set({})
        try:
            return function(*args, **kwargs)
        finally:
            record_costs.reset(token)

    return wrapped

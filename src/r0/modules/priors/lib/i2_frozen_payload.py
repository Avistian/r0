"""Build independent decode documents while retaining immutable numeric tuples."""

from dataclasses import asdict, dataclass, fields, is_dataclass
from itertools import repeat
from operator import is_
from typing import TYPE_CHECKING, Any, cast

from r0.modules.priors.lib.float_matrix import float_matrix_width


@dataclass
class _Field:
    value: Any


def _expand(item: Any) -> Any:
    if TYPE_CHECKING:
        kind = cast("type[Any]", type(item))
    else:
        kind = type(item)
    if kind is float or kind is str or kind is int or kind is bool or item is None:
        return item
    if kind is tuple:
        if TYPE_CHECKING:
            values = cast(tuple[Any, ...], item)
        else:
            values = item
        if len(values) >= 8 and (
            all(map(is_, map(type, values), repeat(float))) or float_matrix_width(values)
        ):
            return values
        return tuple(map(_expand, values))
    if is_dataclass(item) and not isinstance(item, type):
        return frozen_payload(item)
    # Keep standard asdict semantics for mutable containers and custom leaves.
    return asdict(_Field(item))["value"]


def frozen_payload(record: Any) -> dict[str, Any]:
    """Expand admitted I2 dataclasses. All dictionaries are rebuilt on every call."""
    return {f.name: _expand(getattr(record, f.name)) for f in fields(record)}

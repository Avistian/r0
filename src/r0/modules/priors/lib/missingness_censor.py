"""Explicit numeric-tail and encoded-category predicates for observation masks."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class MissingnessCensor:
    kind: str
    values: tuple[float, ...]
    driver: int | None = None
    version: str = "r0-missingness-censor-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-missingness-censor-v1"
            or self.kind not in ("lower", "upper", "inside", "outside", "categories")
            or type(self.values) is not tuple
            or not 1 <= len(self.values) <= 256
            or any(not finite_number(v) for v in self.values)
            or self.driver is not None
            and (type(self.driver) is not int or not 0 <= self.driver < 256)
        ):
            raise ValueError("censoring requires a bounded frozen predicate and optional driver")
        if self.kind in ("lower", "upper") and len(self.values) != 1:
            raise ValueError("one-sided censoring requires one threshold")
        if self.kind in ("inside", "outside") and (
            len(self.values) != 2 or self.values[0] > self.values[1]
        ):
            raise ValueError("interval censoring requires ordered lower and upper thresholds")
        if self.kind == "categories" and (
            len(set(self.values)) != len(self.values)
            or any(v != int(v) or not 0 <= v <= 65535 for v in self.values)
        ):
            raise ValueError("category censoring requires distinct nonnegative integer codes")

    def selected(self, inputs: NDArray[np.float64], columns: tuple[int, ...]) -> NDArray[np.bool_]:
        if self.driver is not None and self.driver >= inputs.shape[1]:
            raise ValueError("censoring driver lies outside input schema")
        values = inputs[:, columns] if self.driver is None else inputs[:, self.driver, None]
        if self.kind == "lower":
            result = values < self.values[0]
        elif self.kind == "upper":
            result = values > self.values[0]
        elif self.kind == "inside":
            result = (values >= self.values[0]) & (values <= self.values[1])
        elif self.kind == "outside":
            result = (values < self.values[0]) | (values > self.values[1])
        else:
            result = np.isin(values, self.values)
        return np.broadcast_to(result, (inputs.shape[0], len(columns)))

    def validate_schema(
        self, schema: tuple[TrainingFeature, ...], columns: tuple[int, ...]
    ) -> None:
        selected = columns if self.driver is None else (self.driver,)
        if max(selected) >= len(schema):
            raise ValueError("censoring column lies outside declared schema")
        if self.kind == "categories" and any(
            schema[c].kind not in ("binary", "categorical", "ordinal")
            or max(self.values) >= len(schema[c].vocabulary)
            for c in selected
        ):
            raise ValueError(
                "category censoring requires declared encoded categories and valid codes"
            )


def censor_from_dict(data: object) -> MissingnessCensor:
    if type(data) is not dict:
        raise ValueError("censoring controls must be an object")
    fields = dict(cast(dict[str, Any], data))
    if type(fields.get("values")) not in (list, tuple):
        raise ValueError("censoring values must be an array")
    fields["values"] = tuple(fields["values"])
    return MissingnessCensor(**fields)

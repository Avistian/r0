"""Versioned per-table function/converter catalog masses, separate from polynomial meta laws."""

import json
import math
from dataclasses import dataclass
from typing import cast

from r0.modules.priors.lib.activation_sampling import finite_number

_PREFIX = "dirichlet-catalog-v1/"
_FUNCTION_NAMES = frozenset(
    (
        "random_function_fct_type",
        "cheap_random_function_fct_type",
        "kumo_random_function_fct_type_v1",
        "kumo_product_function_fct_type_v1",
    )
)


@dataclass(frozen=True, slots=True)
class DirichletCatalogPolicy:
    function_concentration: float
    converter_concentration: float

    def __post_init__(self) -> None:
        if any(
            not finite_number(v) or not 0 < v <= 1e6
            for v in (self.function_concentration, self.converter_concentration)
        ):
            raise ValueError("catalog concentration must be finite in (0,1e6]")

    def encode(self) -> str:
        return _PREFIX + json.dumps(
            [float(self.function_concentration), float(self.converter_concentration)],
            separators=(",", ":"),
        )

    def concentration(self, name: str) -> float | None:
        if name in _FUNCTION_NAMES:
            return self.function_concentration
        return self.converter_concentration if name == "cat_mode" else None


def catalog_policy(policy: str) -> DirichletCatalogPolicy | None:
    if policy in ("shared", "refresh"):
        return None
    if type(policy) is not str or len(policy) > 128 or not policy.startswith(_PREFIX):
        raise ValueError("unsupported categorical preference policy")
    try:
        values = json.loads(policy[len(_PREFIX) :])
        if type(values) is not list or len(cast(list[object], values)) != 2:
            raise ValueError("catalog policy needs two explicit concentrations")
        parsed = DirichletCatalogPolicy(*cast(list[float], values))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid Dirichlet catalog policy") from error
    if parsed.encode() != policy:
        raise ValueError("Dirichlet catalog policy must use its canonical encoding")
    return parsed


def valid_catalog_policy(policy: str, mode: str) -> bool:
    try:
        parsed = catalog_policy(policy)
    except (TypeError, ValueError):
        return False
    return parsed is None or mode == "meta"


@dataclass(frozen=True, slots=True)
class DirichletCatalogWeights:
    draws: tuple[float, ...]
    concentration: float
    version: str = "dirichlet-catalog-weights-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "dirichlet-catalog-weights-v1"
            or type(self.draws) is not tuple
            or not 1 <= len(self.draws) <= 256
            or not finite_number(self.concentration)
            or not 0 < self.concentration <= 1e6
            or any(not finite_number(v) or v <= 0 for v in self.draws)
        ):
            raise ValueError("Dirichlet catalog requires finite positive Gamma draws/concentration")
        try:
            total = math.fsum(self.draws)
        except OverflowError as error:
            raise ValueError("nonfinite Gamma mass total") from error
        if not math.isfinite(total):
            raise ValueError("nonfinite Gamma mass total")

    @property
    def parameter_count(self) -> int:
        return len(self.draws) + 1

    def values(self) -> tuple[float, ...]:
        return self.draws

"""Versioned per-table function, converter and optional activation catalog masses."""

import json
import math
from dataclasses import dataclass
from typing import cast

from r0.modules.priors.lib.activation_sampling import finite_number

_PREFIX = "dirichlet-catalog-v1/"
_PREFIX_V2 = "dirichlet-catalog-v2/"
_ACTIVATION_NAMES = frozenset(("act_type", "act_type_plain", "acts_torch"))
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
    activation_concentration: float | None = None

    def __post_init__(self) -> None:
        values = (self.function_concentration, self.converter_concentration) + (
            (self.activation_concentration,) if self.activation_concentration is not None else ()
        )
        if any(not finite_number(v) or not 0 < v <= 1e6 for v in values):
            raise ValueError("catalog concentration must be finite in (0,1e6]")

    def encode(self) -> str:
        values = [float(self.function_concentration), float(self.converter_concentration)]
        if self.activation_concentration is not None:
            values.append(float(self.activation_concentration))
        return (_PREFIX_V2 if self.activation_concentration is not None else _PREFIX) + json.dumps(
            values,
            separators=(",", ":"),
        )

    @property
    def parameter_count(self) -> int:
        return 2 + int(self.activation_concentration is not None)

    def concentration(self, name: str) -> float | None:
        if name in _ACTIVATION_NAMES:
            return self.activation_concentration
        if name in _FUNCTION_NAMES:
            return self.function_concentration
        return self.converter_concentration if name == "cat_mode" else None


def catalog_policy(policy: str) -> DirichletCatalogPolicy | None:
    if policy in ("shared", "refresh"):
        return None
    if type(policy) is not str or len(policy) > 128:
        raise ValueError("unsupported categorical preference policy")
    prefix = _PREFIX_V2 if policy.startswith(_PREFIX_V2) else _PREFIX
    if not policy.startswith(prefix):
        raise ValueError("unsupported categorical preference policy")
    try:
        values = json.loads(policy[len(prefix) :])
        expected = 3 if prefix == _PREFIX_V2 else 2
        if type(values) is not list or len(cast(list[object], values)) != expected:
            raise ValueError("catalog policy concentration count differs from its version")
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


def catalog_policy_parameter_count(policy: str) -> int:
    parsed = catalog_policy(policy)
    return parsed.parameter_count if parsed is not None else 0

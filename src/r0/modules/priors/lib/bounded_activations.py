"""Explicit production-only saturating primitives; original laws remain unchanged."""

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

BOUND = 1e6
GEOMETRY_VERSION = "geometry-graph-bounded-activations-v1"
PLAN_VERSION = "joint-activation-plan-bounded-v1"
BASE_KINDS = {"exp", "square", "power", "integer_power", "relu_power", "signed_power"}
KINDS = {f"bounded_{kind}_v1" for kind in BASE_KINDS}
_POLICY: ContextVar[bool] = ContextVar("bounded_activation_construction", default=False)


@contextmanager
def construction_policy(version: str) -> Generator[None]:
    token = _POLICY.set(version == GEOMETRY_VERSION)
    try:
        yield
    finally:
        _POLICY.reset(token)


def construction_is_bounded() -> bool:
    return _POLICY.get()


def mapped_kind(
    kind: str, parameters: tuple[tuple[str, float], ...]
) -> tuple[str, tuple[tuple[str, float], ...]]:
    if kind in BASE_KINDS and dict(parameters).get("exponent", 2.0) > 0:
        return f"bounded_{kind}_v1", (*parameters, ("bound", BOUND))
    return kind, parameters


def validate(kind: str, parameters: dict[str, float]) -> None:
    base = kind.removeprefix("bounded_").removesuffix("_v1")
    expected = {"bound"} if base in ("exp", "square") else {"bound", "exponent"}
    if set(parameters) != expected or parameters["bound"] != BOUND:
        raise ValueError("bounded activation v1 requires its explicit 1e6 bound and parameters")
    exponent = parameters.get("exponent", 2.0)
    if exponent <= 0 or (base == "integer_power" and not float(exponent).is_integer()):
        raise ValueError("bounded powers require positive exponents and integer-power integers")


def evaluate(value: torch.Tensor, kind: str, parameters: dict[str, float]) -> torch.Tensor:
    base = kind.removeprefix("bounded_").removesuffix("_v1")
    bound = parameters["bound"]
    if base == "exp":
        limit = math.log(bound)
        transformed = value.clamp_max(limit).exp().clamp_max(bound)
        return torch.where(value >= limit, torch.full_like(value, bound), transformed)
    if base == "square":
        return value.abs().clamp_max(math.sqrt(bound)).square().clamp_max(bound)
    exponent = parameters["exponent"]
    if base == "power" and not float(exponent).is_integer() and torch.any(value < 0):
        raise ValueError(
            "fractional power requires nonnegative inputs; use signed_power explicitly"
        )
    magnitude = torch.relu(value) if base == "relu_power" else value.abs()
    # Saturate in log space before exponentiation, including very large exponents.
    if magnitude.dtype == torch.float32:
        # Even the nearest FP32 neighbors of 1 underflow or saturate for
        # powers above 2**32. Below 2**-64 every positive finite base rounds
        # to 1. Keep parity checks on the original exponent below.
        power = min(max(exponent, 2.0**-64), 2.0**32)
        log_magnitude = magnitude.log()
    else:
        power = exponent
        log_magnitude = magnitude.to(torch.float64).log()
    threshold = math.log(bound) / power
    safe = log_magnitude.clamp_max(threshold)
    result = (safe * power).clamp_max(math.log(bound)).exp().clamp_max(bound)
    result = torch.where(log_magnitude >= threshold, torch.full_like(result, bound), result)
    result = torch.where(magnitude == 0, torch.zeros_like(result), result)
    if base == "signed_power":
        result = result * value.sign()
    elif base in ("power", "integer_power") and float(exponent).is_integer() and int(exponent) % 2:
        result = torch.copysign(result, value)
    return result.to(value.dtype)

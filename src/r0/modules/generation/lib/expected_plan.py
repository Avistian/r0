"""One online call's request-derived expectation; never a sampler/replay cache.

Capture precedes generation. Actual graph validation still reconstructs the
graph independently. Only the later identity comparison may consume this
immutable snapshot; archived/public verification always reconstructs afresh.
"""

import json
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from decimal import DivisionByZero, InvalidOperation, Overflow, getcontext
from io import StringIO
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors import (
    SampledGeometryGraph,
    SampledParentGeometry,
    SampledPipelineGeometry,
)

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest

# An optimization budget, not an admission limit. Larger plans use the old path.
_SNAPSHOT_CHARS = 8 * 1024 * 1024


def _default(value: Any) -> dict[str, Any]:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    raise TypeError("expected a dataclass record")


def _snapshot(value: Any) -> str | None:
    # Avoid asdict's unbounded deep copy. The encoder holds shallow field maps
    # and writes at most this many characters before falling back to rebuilding.
    output = StringIO()
    size = 0
    try:
        for chunk in json.JSONEncoder(default=_default, sort_keys=True).iterencode(value):
            size += len(chunk)
            if size > _SNAPSHOT_CHARS:
                return None
            output.write(chunk)
        return output.getvalue()
    except (TypeError, ValueError, RecursionError, MemoryError):
        return None


def _context() -> tuple[Any, ...] | None:
    context = getcontext()
    # Nonstandard arithmetic contexts retain the complete original path.
    if (
        (
            context.prec,
            context.rounding,
            context.Emin,
            context.Emax,
            context.capitals,
            context.clamp,
        )
        != (28, "ROUND_HALF_EVEN", -999999, 999999, 1, 0)
        or {signal for signal, active in context.traps.items() if active}
        != {InvalidOperation, DivisionByZero, Overflow}
        or np.geterr() != {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
        or np.geterrcall() is not None
        or torch.get_default_dtype() != torch.float32
        or torch.get_default_device() != torch.device("cpu")
    ):
        return None
    return (
        tuple(sorted((signal.__name__, active) for signal, active in context.flags.items())),
        torch.get_default_dtype(),
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
    )


@dataclass(frozen=True, slots=True)
class _Plan:
    request: str
    task_id: int
    recipe: str
    context: tuple[Any, ...]


@dataclass(slots=True)
class _Scope:
    plan: _Plan | None = None
    captures: int = 0
    matching: bool = False


_scope: ContextVar[_Scope | None] = ContextVar("online_expected_plan", default=None)


@contextmanager
def expected_plan_scope() -> Generator[_Scope]:
    scope = _Scope()
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


@contextmanager
def independent_matching() -> Generator[None]:
    token = _scope.set(None)
    try:
        yield
    finally:
        _scope.reset(token)


def capture_expected_plan(request: "RunRequest", task_id: int, recipe: Any) -> None:
    scope = _scope.get()
    if scope is None or scope.matching:
        return
    scope.captures += 1
    scope.plan = None
    if scope.captures != 1 or request.construction is None:
        return
    if type(recipe) not in (SampledGeometryGraph, SampledPipelineGeometry, SampledParentGeometry):
        return
    if json.loads(request.construction.controls_json).get("topology") not in (
        "geometry",
        "attachment-geometry",
        "motif-geometry",
        "chain-skip-geometry",
    ):
        return
    # Conservative numeric metadata proxy, not a JSON-size or admission bound.
    # Opting out early may forgo reuse of a fitting plan; it only restores the
    # original construction/matching path. The hard encoding cap still applies.
    if recipe.graph.admission.planned_parameters > _SNAPSHOT_CHARS // 16:
        return
    context = _context()
    if context is None:
        return
    identity = _snapshot(request)
    if identity is None:
        return
    document = _snapshot(recipe)
    if document is not None:
        scope.plan = _Plan(identity, task_id, document, context)


def take_expected_plan(request: "RunRequest", task_id: int) -> dict[str, Any] | None:
    scope = _scope.get()
    if scope is None or not scope.matching:
        return None
    plan, scope.plan = scope.plan, None
    if plan is None or plan.task_id != task_id or plan.context != _context():
        return None
    if plan.request != _snapshot(request):
        return None
    try:
        return json.loads(plan.recipe)
    except MemoryError:
        return None

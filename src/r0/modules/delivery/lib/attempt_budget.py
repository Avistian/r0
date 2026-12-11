"""Explicit wall-time reservations for complete benchmark matrices."""

import math
from typing import Any


def plan_benchmark_budget(
    kind: str,
    budgets: dict[str, float],
    *,
    repetitions: int,
    batch_count: int = 1,
) -> dict[str, Any]:
    if type(repetitions) is not int or not 1 <= repetitions <= 3:
        raise ValueError("repetitions must be 1..3")
    if type(batch_count) is not int or batch_count < 1:
        raise ValueError("batch count must be a positive integer")
    if kind == "supply":
        counts = {"pilot": batch_count, "comparison": 8 * repetitions, "diagnostic": 1}
    elif kind == "delivery":
        counts = {"pilot": 11, "comparison": 7 * repetitions, "recovery": 1}
    else:
        raise ValueError("unknown benchmark budget kind")
    if type(budgets) is not dict or set(budgets) != {*counts, "overhead"}:
        raise ValueError(f"{kind} attempt budgets require exactly {sorted([*counts, 'overhead'])}")
    if any(
        type(v) not in (int, float) or not 0 < v <= 86400 or not math.isfinite(v)
        for v in budgets.values()
    ):
        raise ValueError("attempt budgets must be finite positive numbers")
    caps = {name: float(budgets[name]) for name in counts}
    overhead = float(budgets["overhead"])
    required = sum(caps[name] * count for name, count in counts.items()) + overhead
    if not math.isfinite(required) or required > 86400:
        raise ValueError("complete benchmark budget exceeds 86400 seconds")
    return {
        "version": "explicit-attempt-budgets-v1",
        "required_seconds": required,
        "attempt_counts": counts,
        "attempt_seconds": caps,
        "overhead_seconds": overhead,
        "cleanup_seconds": min(10.0, overhead / 10),
    }


def validate_attempt_budgets(
    kind: str,
    budgets: dict[str, float] | None,
    max_seconds: float,
    repetitions: int,
    batch_count: int = 1,
) -> dict[str, float] | None:
    ceiling = 3600 if budgets is None else 86400
    if (
        type(max_seconds) not in (int, float)
        or not 0 < max_seconds <= ceiling
        or not math.isfinite(max_seconds)
    ):
        raise ValueError(f"benchmark requires a positive budget of at most {ceiling} seconds")
    if budgets is None:
        return None
    plan = plan_benchmark_budget(kind, budgets, repetitions=repetitions, batch_count=batch_count)
    if plan["required_seconds"] > max_seconds:
        raise ValueError("complete benchmark matrix plus overhead exceeds max_seconds")
    return {name: float(value) for name, value in budgets.items()}

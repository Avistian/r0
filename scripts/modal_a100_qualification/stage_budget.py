"""Reserve every sustained qualification stage before allocating a container."""

import math
from typing import Any, cast

CPU_STEPS = (
    "prepare-replay",
    "audit-inventory",
    "check-dimensions",
    "export-compact",
    "prepare-rolling",
)
GPU_AUXILIARY_STEPS = ("supply-audit", "delivery-audit", "delivery-cost")
GPU_STEPS = (
    "supply",
    "supply-audit",
    "delivery",
    "delivery-audit",
    "delivery-cost",
    "train-replay",
    "train-compact",
    "train-rolling",
)


def _seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 86400:
        raise ValueError(f"{name} must be finite positive seconds")
    return float(value)


def qualification_schedule(run: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any] | None:
    from modal_a100_qualification.rolling_scaling import scaling_schedule

    if "rolling_scaling" in run:
        return scaling_schedule(run, resources)
    if resources["mode"] == "smoke":
        return None
    stages = cast(dict[str, Any], run.get("stage_budgets"))
    attempts = cast(dict[str, Any], run.get("benchmark_budgets"))
    if type(stages) is not dict or stages.get("version") != "qualification-stage-budgets-v1":
        raise ValueError(
            "sustained qualification requires explicit stage_budgets version "
            "qualification-stage-budgets-v1; prepare a new complete-schedule packet"
        )
    if set(stages) != {
        "version",
        "cpu_steps",
        "gpu_auxiliary_steps",
        "phase_overhead_seconds",
        "step_overhead_seconds",
    }:
        raise ValueError("stage_budgets must declare every CPU/auxiliary stage and overhead")
    if (
        type(attempts) is not dict
        or set(attempts) != {"version", "supply", "delivery"}
        or attempts.get("version") != "explicit-attempt-budgets-v1"
    ):
        raise ValueError(
            "sustained qualification requires explicit-attempt-budgets-v1 benchmark_budgets"
        )
    from r0.modules.delivery import plan_benchmark_budget

    benchmark = {
        kind: plan_benchmark_budget(
            kind, attempts[kind], repetitions=resources["repetitions"], batch_count=1
        )
        for kind in ("supply", "delivery")
    }
    step_overhead = _seconds(stages["step_overhead_seconds"], "step overhead")
    phase_overhead = _seconds(stages["phase_overhead_seconds"], "phase overhead")
    if phase_overhead < 10:
        raise ValueError("phase overhead must include the ten-second cleanup reserve")
    caps: dict[str, dict[str, float]] = {"cpu": {}, "gpu": {}}
    for phase, key, names in (
        ("cpu", "cpu_steps", CPU_STEPS),
        ("gpu", "gpu_auxiliary_steps", GPU_AUXILIARY_STEPS),
    ):
        values = cast(dict[str, Any], stages[key])
        if type(values) is not dict or set(values) != set(names):
            raise ValueError(f"{key} requires exactly {', '.join(names)}")
        for name in names:
            caps[phase][name] = _seconds(values[name], name) + step_overhead
    for name in ("supply", "delivery"):
        required = benchmark[name]["required_seconds"]
        if required > resources["benchmark_seconds"]:
            raise ValueError(f"{name} full matrix exceeds benchmark_seconds allocation")
        caps["gpu"][name] = required + step_overhead
    for transport in ("replay", "compact", "rolling"):
        caps["gpu"][f"train-{transport}"] = (
            _seconds(run["training"]["max_wall_seconds"], "training wall") + step_overhead
        )
    phases = {}
    for phase, names in (("cpu", CPU_STEPS), ("gpu", GPU_STEPS)):
        ordered = {name: caps[phase][name] for name in names}
        if any(cap > resources["step_seconds"] for cap in ordered.values()):
            raise ValueError(f"{phase} stage plus step overhead exceeds step_seconds")
        required = sum(ordered.values()) + phase_overhead
        if not math.isfinite(required) or required > resources[f"{phase}_seconds"]:
            raise ValueError(
                f"{phase} full stage schedule plus phase overhead exceeds phase allocation"
            )
        phases[phase] = {"stage_seconds": ordered, "required_seconds": required}
    return {
        "version": stages["version"],
        "benchmark_plans": benchmark,
        "phases": phases,
        "step_overhead_seconds": step_overhead,
        "phase_overhead_seconds": phase_overhead,
        "scope": "Complete worst-case schedule reservations; no stage is silently truncated",
    }


def stage_deadline(
    steps: list[dict[str, Any]],
    index: int,
    *,
    now: float,
    phase_deadline: float,
    step_seconds: float,
    sustained: bool,
) -> float:
    if not sustained:
        if now >= phase_deadline:
            raise TimeoutError("phase allowance exhausted before next stage")
        return min(phase_deadline, now + step_seconds)
    remaining = sum(step["seconds"] for step in steps[index:])
    if now + remaining > phase_deadline:
        raise TimeoutError(
            "remaining phase cannot fund every full declared stage; no stage launched"
        )
    return now + steps[index]["seconds"]

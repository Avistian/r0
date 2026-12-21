"""Conditional 50M projections for the medium model. These never authorize spending."""

import math

from graph_supply import demand

from . import budget, plan

TARGETS = tuple(50 * n for n in plan.COUNTS) if budget.RISING else (49_057_200, 822_400, 120_400)


def project(h, *, capacity, target):
    """Reuse the measured shape law, worker size and A100 in this stage only.

    The wait threshold is a strict lower bound on sustainable table supply.
    It assumes perfect overlap, with no transfer cost, jitter or finite queues.
    The MFU thresholds also require a faster model if even a full queue is slow.
    """
    n = h["tables"]
    if not (
        type(n) is int
        and n > 0
        and type(target) is int
        and target > 0
        and 0 < capacity < math.inf
        and 0 < h["model_s"] <= h["active_s"] <= h["worker_s"] < math.inf
        and 0 < h["flops"] <= demand.PEAK * h["model_s"]
    ):
        raise ValueError("invalid performance interval")
    work = h["flops"] / demand.PEAK
    speed = n / h["model_s"]
    wait_floor = 0.95 * speed
    minimum = 0.30 * n / work
    cost_per_second = float(budget.rate(64))
    scaled_rate = cost_per_second * target / n
    return dict(
        target=target,
        measured=n,
        active_usd=scaled_rate * h["active_s"],
        repeat_worker_usd=scaled_rate * h["worker_s"],
        supply_usd=cost_per_second * target / capacity,
        worker_mfu=work / h["worker_s"],
        capacity_tps=capacity,
        wait_limit_tps=wait_floor,
        mfu30_tps=minimum,
        mfu50_tps=0.5 * n / work,
        supply_gain_for_wait=max(1.0, wait_floor / capacity),
        supply_gain_for_mfu30=max(1.0, minimum / capacity),
        model_gain_for_mfu30=max(1.0, minimum / speed),
    )


def project_run(stages):
    if [r["stage"] for r in stages] != list("ABC"):
        raise ValueError("cannot extrapolate across missing or reordered stages")
    result = []
    for r, n, target in zip(stages, plan.COUNTS, TARGETS, strict=True):
        if r["hardware"]["tables"] != n:
            raise ValueError("incomplete rehearsal stage")
        item = project(r["hardware"], capacity=r["ideal_supply"]["capacity_tps"], target=target)
        result.append(dict(stage=r["stage"], **item))
    return result

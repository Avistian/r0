"""Price the remaining windows from verified active time, separately by stage."""

import json
import math
from decimal import ROUND_UP, Decimal

from graph_supply import stability
from rehearsal import budget

# Per-hour inputs for this campaign only. See docs/verification/pretrain/runbook.md.
HOURLY = Decimal("2.69") + 64 * Decimal("0.04730") + budget.RAM * Decimal("0.008")


def _cost(seconds):
    resources = budget.resources(64, 800)
    wall = seconds + resources["startup_timeout"] + resources["scaledown_window"] + 60
    return (HOURLY * wall / 3600 + Decimal("0.16")).quantize(Decimal("1e-8"), rounding=ROUND_UP)


def price(cores, timeout):
    if cores != 64:
        raise ValueError("unexpected metered CPU allocation")
    budget.resources(cores, timeout)
    return _cost(timeout)


def reservations(calls):
    return sum(price(64, c["timeout"]) for c in calls)


def quote(calls, reports):
    """Use the slower of recent and pooled work ratios within the measured stage.

    The pilot startup, compilation and qualification are per-call work. Never
    multiply them by the table count. Keep the original reservation as a floor
    for each call. For a new stage carry any slowdown from the prior stage
    onto the new stage's own shape calibration until it is qualified.
    """
    if not reports or len(reports) >= len(calls):
        raise ValueError("missing measurement or no work left")
    stage = calls[len(reports)]["stage"]
    measured = reports[-1]["stage"]
    observed = expected = 0.0
    latest = 1.0
    overhead = 210.0
    for r, call in zip(reports, calls[: len(reports)], strict=True):
        hw = r["hardware"]
        seconds = hw["model_s"] + hw["wait_s"]
        if (
            r["stage"] != call["stage"]
            or hw["tables"] != call["tables"]
            or not 0 < hw["model_s"] <= seconds <= r["seconds"] < math.inf
        ):
            raise ValueError("invalid active time measurement")
        if call["stage"] == measured:
            observed += seconds
            expected += call["active_s"]
            latest = seconds / call["active_s"]
            overhead = max(210.0, r["seconds"] - seconds - call["overhead_s"])
    ratio = max(latest, observed / expected)
    basis = "same_stage" if measured == stage else "prior_stage_qualification"
    if measured != stage:
        ratio = max(1.0, ratio)
    remaining = Decimal(0)
    durations = []
    for c in calls[len(reports) :]:
        factor = ratio if c["stage"] == stage else max(1.0, ratio)
        t = c["active_s"] * factor + c["overhead_s"] + overhead
        durations.append(t)
        modeled = _cost(math.ceil(t) + 90)
        remaining += max(modeled, price(64, c["timeout"]))
    return dict(factor=ratio, basis=basis, budget=remaining, seconds=durations[0])


def check(root, booked, calls, allowance):
    reports = [json.loads((root / r["packet"]["job"] / "audit.json").read_bytes()) for r in booked]
    call = calls[len(reports)]
    result = quote(calls, reports)
    deadline = call["timeout"] - 90
    print(
        f"stage=price basis={result['basis']} applied_time_ratio={result['factor']:.4f} "
        f"next_worker_seconds={result['seconds']:.1f} available_seconds={deadline} "
        f"remaining_guard_usd={result['budget']:.2f} remaining_cap_usd={allowance:.2f} "
        f"scheduled_reservations_usd={reservations(calls[len(reports) :]):.2f}",
        flush=True,
    )
    if result["budget"] > allowance:
        raise stability.Stop("measured remaining campaign exceeds budget")
    if result["seconds"] > deadline:
        raise stability.Stop("measured worker time exceeds next segment deadline")
    return result["budget"]

"""Price the next configured model on the exact shapes of both smaller rehearsals.

Offline only. A capacity formula cannot certify GPU memory. Preserve every group
boundary when splitting larger batches. This avoids granting unmeasured speedups
from sorting, merging or padding the data.
"""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from graph_supply import demand, step_schedule


def split(group):
    head, n, f, b = group
    if type(head) is not int or head not in (0, 1) or type(b) is not int or b < 1:
        raise ValueError("invalid batch")
    # Use the general full-model schedule, without any special benchmark overrides.
    plan = step_schedule.select(n, f)
    while b:
        k = min(b, plan.batch)
        trial = replace(plan, batch=k, row_tile=min(n * k, plan.row_tile)).balanced()
        if not (0 < trial.peak_gib <= step_schedule.HIGH and trial.batch >= 1):
            raise ValueError("batch needs separate qualification")
        yield trial
        b -= k


def repack(batches):
    aggregates = dict(
        original_groups=0,
        new_groups=0,
        split_groups=0,
        checkpointed=0,
        classification=0,
        tables=0,
        cells=0,
        rows=0,
        paper_work=0,
        max_estimate=0.0,
    )
    for group in batches:
        head, n, f, b = group
        used = 0
        for plan in split(group):
            used += plan.batch
            aggregates["paper_work"] += 3 * demand.batch_forward_flops(
                n,
                f,
                demand.context_size(n),
                bool(head),
                plan.batch,
                plan.options()["schedule"],
                profile="paper",
            )
            aggregates["new_groups"] += 1
            aggregates["checkpointed"] += plan.recompute
            aggregates["max_estimate"] = max(plan.peak_gib, aggregates["max_estimate"])
            aggregates["split_groups"] += int(used == plan.batch and plan.batch < b)
        if used != b:
            raise ValueError("lost tables in batch")
        aggregates["original_groups"] += 1
        aggregates["classification"] += head * b
        aggregates["tables"] += b
        aggregates["cells"] += n * f * b
        aggregates["rows"] += n * b
    if not aggregates["tables"]:
        raise ValueError("empty batch list")
    return aggregates


def scenario(cost, plan, mfu):
    """What if these shapes trained at an earlier variable-shape MFU?"""
    n = plan["tables"]
    target = int(cost["target"])
    small = float(cost["active_usd"])
    seconds = float(cost["active_s"])
    floor = float(cost["supply_floor_usd"])
    extra = float(cost["budgeted_worker_usd"]) - small
    if (
        not 0 < mfu <= 1
        or not 0 < n == int(cost["observed"]) <= target
        or not all(0 < x < math.inf for x in (small, seconds, plan["paper_work"], floor))
        or not 0 <= extra < math.inf
    ):
        raise ValueError("invalid projection")
    compute = plan["paper_work"] * (target / n) / (demand.PEAK * mfu) * (small / seconds)
    active = max(compute, floor)
    return dict(mfu=mfu, compute=compute, active=active, plus_overhead=active + extra)


def first_stage(cost, trial, ratio, limit):
    """Minimum effective A pace at a spending limit, keeping B, C and overhead fixed."""
    if ratio is None:
        return None
    n = int(cost["target"])
    charge = float(cost["active_usd"])
    seconds = float(cost["active_s"])
    floor = float(cost["supply_floor_usd"])
    if (
        cost["stage"] != "A"
        or len(trial) != 3
        or not all(0 < x < math.inf for x in (n, charge, seconds, floor, ratio, limit))
        or not all(0 < p["active"] <= p["plus_overhead"] < math.inf for p in trial)
        or not 0 < trial[0]["compute"] <= trial[0]["active"]
        or not 0 < trial[0]["mfu"] <= 1
    ):
        raise ValueError("invalid first-stage budget")
    first = trial[0]
    fixed = (sum(p["plus_overhead"] for p in trial) - first["active"]) * ratio
    available = limit - fixed
    per_second = charge / seconds
    work = first["compute"] * first["mfu"]
    return dict(
        fixed=fixed,
        available=available,
        capacity=n * per_second / floor,
        target30=0.3 * n * per_second / work,
        required=n * per_second * ratio / available if available > 0 else None,
        mfu=work * ratio / available if available > 0 else None,
    )


def parameters():
    import torch

    from r0.modules.model import TabICLv2, TabICLv2Config

    def count(profile, task):
        config = TabICLv2Config(profile=profile, task=task, v2_layout=True)
        model = TabICLv2(config, rng=torch.Generator().manual_seed(36701))
        return sum(p.numel() for p in model.parameters())

    return {
        profile: {task: count(profile, task) for task in ("classification", "regression")}
        for profile in ("medium", "paper")
    }


def inventory(root):
    from rehearsal import budget, live, plan

    stages = live.index(root)
    result = {}
    for s, record in stages.items():
        batches = [b for w in record["windows"] for b in w["batches"]]
        group = repack(batches)
        if [group["tables"] - group["classification"], group["classification"]] != record["goals"]:
            raise ValueError("changed specialist inventory")
        group["inventory"] = hashlib.sha256((root / (s + ".json")).read_bytes()).hexdigest()
        result[s] = group
    return dict(
        arm="rising" if budget.RISING else "control",
        version=plan.VERSION,
        profiles=parameters(),
        stages=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measured = inventory(args.root)
    with args.out.open("x") as stream:
        json.dump(measured, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(measured)

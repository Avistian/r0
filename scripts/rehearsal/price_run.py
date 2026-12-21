"""What would fifty million tables cost at the two measured training recipes?"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

from graph_supply import demand, review_rules

from . import budget, height, plan, rising

RATE = float(budget.rate(64))
CONTROL = (981200, 16400, 2400)
TARGETS = {"control": (49_057_200, 822_400, 120_400), "rising": (45_000_000, 3_500_000, 1_500_000)}


def table(root, name):
    """Use only the aggregate files sealed by the rehearsal audit."""
    summary = json.loads((root / "summary.json").read_bytes())
    raw = (root / f"{name}.csv").read_bytes()
    if (
        summary["curve"] != "COMPLETE"
        or summary["tables"] != 1_000_000
        or summary["files"][name + ".csv"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("unverified comparison evidence")
    return list(csv.DictReader(io.StringIO(raw.decode())))


def scale(h, *, target, steps, paper, exit_s, fast_s, fast_check_s):
    """One synchronous exit per stage. Estimate the number of intermediate checks anew.

    The remaining observed worker time includes the synthetic checks, startup,
    checkpointing, exposed supply delays and ordinary IPC at the measured cadence.
    There is no charge here for an incident, retries or a change of platform.
    """
    n = h["tables"]
    if not (
        0 < n <= target
        and 0 < h["model_s"] <= h["active_s"] <= h["worker_s"] - exit_s - fast_s < math.inf
        and 0 < h["flops"] / demand.PEAK <= h["model_s"]
        and 0 < h["capacity_tps"] < math.inf
        and 0 < exit_s < math.inf
        and 0 < fast_check_s < math.inf
        and 0 <= fast_s < math.inf
        and 0 < steps <= n
        and (steps >= review_rules.EVERY) == (fast_s > 0)
        and 0 < paper < math.inf
    ):
        raise ValueError("invalid projection interval")
    ratio = target / n
    expected = steps * target // (n * review_rules.EVERY)
    observed = steps // review_rules.EVERY
    active = h["active_s"] * ratio
    worker = (h["worker_s"] - exit_s - fast_s) * ratio + exit_s + expected * fast_check_s
    supply = target / h["capacity_tps"]
    peak = paper * ratio / demand.PEAK
    return dict(
        target=target,
        observed=n,
        observed_flops=h["flops"],
        paper_flops=paper,
        observed_worker_s=h["worker_s"],
        observed_active_s=h["active_s"],
        observed_steps=steps,
        exit_s=exit_s,
        fast_check_s=fast_check_s,
        projected_checks=expected,
        additional_fast_checks=expected - math.floor(observed * ratio),
        active_s=active,
        worker_s=worker,
        repeat_all_s=h["worker_s"] * ratio,
        active_usd=RATE * active,
        budgeted_worker_usd=RATE * worker,
        supply_floor_s=supply,
        supply_floor_usd=RATE * supply,
        paper_peak_s=peak,
        at_30_usd=RATE * peak / 0.30,
        at_50_usd=RATE * peak / 0.50,
        paper_min_mfu_1250=RATE * peak / 1250,
        paper_min_mfu_900=RATE * peak / 900,
        paper_supply_constrained_usd=RATE * max(supply, peak / 0.30),
        paper_supply_constrained_50_usd=RATE * max(supply, peak / 0.50),
    )


def inventory(arm, stage):
    if budget.RISING:
        raise ValueError("perform a two-arm analysis in the default environment")
    if arm == "rising":
        cases = [rising.case(w) for w in rising.windows() if w.stage == stage]
    elif arm == "control":
        cases = [plan.case(w) for w in plan.selected(stage)]
    else:
        raise ValueError("unexpected comparison arm")
    return height.summarize(arm, [(c, c.series()) for c in cases])


def paid_review(row):
    """Use the worker clock for a worker projection. The local evaluator has its own clock."""
    seconds = float(row.get("worker_seconds", "nan"))
    if not 0 < seconds < math.inf:
        raise ValueError("invalid review duration on reserved worker")
    return seconds


def project(root, arm, fast_check_s):
    version = plan.VERSION if arm == "control" else rising.VERSION
    if json.loads((root / "summary.json").read_bytes())["version"] != version:
        raise ValueError("different experiment")
    timings, counts, reviews = (table(root, name) for name in ("timings", "inventory", "reviews"))
    expected = CONTROL if arm == "control" else rising.COUNTS
    for s, target, size, h, c in zip("ABC", TARGETS[arm], expected, timings, counts, strict=True):
        shape = inventory(arm, s)
        if not (
            h["stage"] == s == c["stage"]
            and int(h["tables"]) == int(c["tables"]) == size == shape["tables"]
            and int(h["microbatches"]) == shape["batches"]
            and int(h["flops"]) == shape["medium_flops"]
        ):
            raise ValueError("mismatched operator clock and shape inventory")
        steps = int(c["classification_steps"]) + int(c["regression_steps"])
        measured = {k: float(h[k]) for k in ("model_s", "worker_s", "active_s", "capacity_tps")}
        measured.update(tables=size, flops=int(h["flops"]))
        stage = [r for r in reviews if r["stage"] == s and int(r["stage_updates"]) > 0]
        exits = [r for r in stage if r["scope"] == s]
        micro = [r for r in stage if r["scope"] == "fast"]
        if (
            len(exits) != 1
            or int(exits[0]["stage_updates"]) != steps
            or len(micro) != steps // review_rules.EVERY
        ):
            raise ValueError("incomplete review history")
        times = scale(
            measured,
            target=target,
            steps=steps,
            paper=shape["paper_flops"],
            exit_s=paid_review(exits[0]),
            fast_s=sum(paid_review(r) for r in micro),
            fast_check_s=fast_check_s,
        )
        yield dict(arm=arm, stage=s, **times)


def estimate(control, rising_root):
    durations = [
        paid_review(r)
        for root in (control, rising_root)
        for r in table(root, "reviews")
        if r["scope"] == "fast" and int(r["stage_updates"]) > 0
    ]
    if not durations:
        raise ValueError("missing measured fast review time")
    cost = median(durations)
    for arm, root in (("control", control), ("rising", rising_root)):
        yield from project(root, arm, cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--rising", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(estimate(args.control, args.rising))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

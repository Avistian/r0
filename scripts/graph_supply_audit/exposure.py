"""What reaches the learner under a measured 50-million-table plan.

Keep the measured financial result separate from the loss of width and length
coverage. If a probe drew unusually cheap shapes, compute an additional
one-sided sensitivity at that probe's measured MFU. Never improve the rate of a
probe that happened to draw expensive shapes.
"""

import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from graph_supply import campaign, demand, strata

from . import report, size_law, training_cost

CAPS = dict(zip(training_cost.SHARES, demand.STAGES, strict=True))


@lru_cache(maxsize=24)
def expected(recipe, cap):
    p, q = size_law.heights(recipe, cap), size_law.widths(recipe)
    n = np.arange(64 if cap == 4096 else 400, cap + 1)
    f = np.arange(1, 513)
    cls = 0.6667 if cap == 4096 else 0.675
    mean = 0.0
    for head, prob in ((True, cls), (False, 1 - cls)):
        mean += 3 * prob * size_law.work(n, p[n], f, q[f], head)
    return mean


def normalize(row, packet_s):
    measured = training_cost.rate(row, packet_s=packet_s)
    observed = int(row["flops"]) / int(row["tables"])
    if observed <= 0:
        raise ValueError("invalid work per table")
    mean = expected(measured.recipe, CAPS[measured.stage])
    factor = min(1.0, observed / mean)
    rate = measured.planning * factor
    # Also discount worker lifetime throughput for repeated short windows.
    # Applying the adjustment to setup too is intentionally conservative.
    packet_rate = measured.cold * factor
    return replace(measured, planning=rate, cold=packet_rate), dict(
        phase=measured.phase,
        stage=measured.stage,
        observed_gflop=observed / 1e9,
        expected_gflop=mean / 1e9,
        planning=measured.planning,
        conservative=rate,
        packet=measured.cold,
        conservative_packet=packet_rate,
    )


def inventory(stages):
    by_stage = {s["stage"]: s for s in stages}
    if set(by_stage) != set(CAPS) or len(stages) != 3:
        raise ValueError("need one allocation per stage")
    target = training_cost.TARGET
    remaining = target - sum(r["tables"] for r in stages if r["stage"] != "A")
    if not 200 <= remaining <= by_stage["A"]["tables"]:
        raise ValueError("cannot cover exactly 50M tables")
    result = []
    cursor = 0
    for stage, cap in CAPS.items():
        item = by_stage[stage]
        count = remaining if stage == "A" else item["tables"]
        if item["tables"] <= 0:
            raise ValueError("invalid inventory")
        more = round(item["additional_draws"] * count / item["tables"])
        if count <= 0 or count % 200 or (stage != "A" and more):
            raise ValueError("invalid inventory")
        if stage == "A":
            quotas = strata.quotas(count)
            cls = sum(v for (_, k, _), v in quotas.items() if k)
            equal = 13 * count // 200
        else:
            cls = 135 * (count // 200)
            equal = 0
        result.append(
            dict(
                stage=stage,
                cap=cap,
                first=cursor,
                end=cursor + count,
                seed_begin=campaign.start(cursor),
                seed_end_exclusive=campaign.start(cursor + count),
                tables=count,
                classification=cls,
                regression=count - cls,
                estimated_fresh_graphs=count - equal - more,
                estimated_additional_draws=more,
                equal=equal,
            )
        )
        cursor += count
    return result


def exposure(item, recipe):
    n = item["tables"]
    p = size_law.heights(recipe, item["cap"])
    q = size_law.widths(recipe)

    def mass(a, start):
        return round(float(a[start:].sum()) * n)

    return dict(
        recipe=recipe,
        stage=item["stage"],
        tables=n,
        mean_rows=float(p @ np.arange(len(p))),
        mean_width=float(q @ np.arange(len(q))),
        rows_ge_1024=mass(p, 1024),
        rows_ge_2048=mass(p, 2048),
        above_4096=mass(p, 4097),
        above_25000=mass(p, 25001),
        width_ge_128=mass(q, 128),
        width_ge_256=mass(q, 256),
        width_512=mass(q, 512),
        rows_ge_2048_width_ge_256=round(float(p[2048:].sum() * q[256:].sum()) * n),
    )


def build(root, out, phases):
    packets = training_cost._index(root, "a100-packets")
    records = training_cost._index(root, "variable")
    samples = []
    comparisons = []
    for phase in phases:
        packet = packets[phase]
        row = records[phase]
        if int(packet["affinity"]) != int(row["cores"]):
            raise ValueError("incorrect CPU charge")
        sample, comparison = normalize(row, float(packet["wall_s"]))
        samples.append(sample)
        comparisons.append(comparison)
    costs = []
    for mode in ("planning", "packet"):
        for margin in (0.0, 0.05, 0.10, 0.20):
            options = dict(mode=mode, slowdown=margin)
            minimum = training_cost.minimum(samples, **options)
            for usd in (900, 1250):
                _, total = training_cost.project(samples, usd, **options)
                costs.append(dict(minimum_usd=minimum, **total))
    floor = costs[0]["minimum_usd"]
    allocated, summary = training_cost.project(samples, floor)
    exact = inventory(allocated)
    candidates = [exposure(r, recipe) for recipe in ("M", "L", "C", "D", "C1024") for r in exact]
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in [
        ("work", comparisons),
        ("sensitivity", costs),
        ("inventory", exact),
        ("tails", candidates),
    ]:
        report._write(out, name, rows)
    print("minimum", floor, "qualified", summary["qualified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("phases", nargs="+")
    args = p.parse_args()
    build(args.audit, args.out, args.phases)

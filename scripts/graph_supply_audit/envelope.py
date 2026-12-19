"""What the exact proposed inventory would demand from one container.

Counts never change under stress. Compare continuous production with
a conservative cold refill between pairs of consecutive windows.
All monetary outputs are modeled. This command has no submission path.
"""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from graph_supply import campaign, demand, variable_pool

from . import exposure, report, training_cost

PHASES = ("contextA", "contextA2", "long25", "long60")


@dataclass(frozen=True)
class Measurement:
    phase: str
    stage: str
    workers: int
    cores: int
    memory_gib: int
    tables: int
    seconds: float
    packet_s: float
    ceiling: float
    gflops: float

    def __post_init__(self):
        if not (
            0 < self.workers < self.cores <= 64
            and 0 < self.memory_gib <= 128
            and self.tables >= 200
            and self.tables % 200 == 0
            and 0 < self.seconds <= self.packet_s < math.inf
            and 0 < self.ceiling < math.inf
            and 0 < self.gflops < math.inf
        ):
            raise ValueError("invalid measured envelope")


def demand_row(m, gflops, target):
    """Mean-rate bound only. Worker capacity ignores queue jitter and transfer."""
    if not (0 < gflops < math.inf and 0 < target <= 1):
        raise ValueError("invalid demand")
    required = target * demand.PEAK / (gflops * 1e9)
    return dict(
        phase=m.phase,
        stage=m.stage,
        target_pct=target * 100,
        workers=m.workers,
        mean_gflops=gflops,
        tables_s=required,
        worker_ceiling=m.ceiling,
        min_workers=math.floor(0.95 * required * m.workers / m.ceiling) + 1,
        wait_floor_pct=100 * max(0.0, 1 - m.ceiling / required),
        capacity_possible=m.ceiling > 0.95 * required,
    )


def price(m, tables, gflops, *, mode, slowdown):
    """Preserve worker time, charge a complete start even for a short last window."""
    if not (
        type(tables) is int
        and 0 < tables <= campaign.TABLES
        and tables % 200 == 0
        and mode in ("steady", "refill")
        and 0 <= slowdown <= 1
        and 0 < gflops < math.inf
    ):
        raise ValueError("invalid training window estimate")
    # Keep the more expensive of the sampled work and proposed distribution.
    # Charge all work including stalls. An initially full buffer cannot give
    # a sustained rate above the workers' observed service capacity.
    unit = max(m.seconds / m.tables, 1 / m.ceiling) * max(1.0, gflops / m.gflops) * (1 + slowdown)
    cold = m.packet_s - m.seconds
    start = max(180.0, cold)
    gap = cold if mode == "refill" else 0
    sessions = 0
    current = 0
    for first in range(0, tables, m.tables):
        train = min(tables - first, m.tables) * unit
        if start + train > training_cost.WINDOW:
            raise ValueError("one window exceeds a session")
        if not current or current + gap + train > training_cost.WINDOW:
            current = start + train
            sessions += 1
        else:
            current += gap + train
    windows = (tables + m.tables - 1) // m.tables
    work_s = tables * unit
    setup_s = sessions * start
    refill_s = (windows - sessions) * gap
    paid = setup_s + refill_s + work_s
    rate = training_cost.unit_price(m.cores, m.memory_gib)
    return dict(
        phase=m.phase,
        stage=m.stage,
        tables=tables,
        windows=windows,
        sessions=sessions,
        mode=mode,
        slowdown_pct=100 * slowdown,
        cores=m.cores,
        memory_gib=m.memory_gib,
        work_s=work_s,
        setup_s=setup_s,
        refill_s=refill_s,
        hours=paid / 3600,
        run_usd=paid * rate,
        price=paid * rate / (1 - training_cost.RESERVE),
    )


def load(root):
    packets = training_cost._index(root, "a100-packets")
    runs = training_cost._index(root, "variable")
    for name in PHASES:
        record = runs[name]
        wall = float(packets[name]["wall_s"])
        r = training_cost.rate(record, packet_s=wall)
        spec = variable_pool.configuration(name)
        if not (
            r.stage == spec.stage
            and spec.count == int(record["tables"])
            and r.recipe == spec.recipe
            and spec.workers == int(record["workers"])
            and int(packets[name]["affinity"]) == r.cores
        ):
            raise ValueError("unexpected worker configuration")
        yield Measurement(
            name,
            r.stage,
            spec.workers,
            r.cores,
            r.memory_gib,
            spec.count,
            float(record["seconds"]),
            wall,
            r.ceiling,
            int(record["flops"]) / spec.count / 1e9,
        )


def build(root, schedule, out):
    with schedule.open() as stream:
        counts = list(csv.DictReader(stream))
    if [r["stage"] for r in counts] != list("ABC") or sum(
        int(r["tables"]) for r in counts
    ) != campaign.TABLES:
        raise ValueError("expected exact schedule")
    trials = list(load(root))
    demand_rows = []
    rows = []
    for r in counts:
        stage = r["stage"]
        tables = int(r["tables"])
        per_table = int(r["flops"]) / tables / 1e9
        for m in trials:
            if stage != m.stage:
                continue
            spec = variable_pool.configuration(m.phase)
            if r.get("recipe") != spec.recipe:
                raise ValueError("unmeasured height recipe")
            if (tables + m.tables - 1) // m.tables != int(r["windows"]):
                raise ValueError("inconsistent window count")
            for target in (0.30, 0.50):
                demand_rows.append(demand_row(m, per_table, target))
            expected = exposure.expected(spec.recipe, exposure.CAPS[stage]) / 1e9
            for mode in ("steady", "refill"):
                for slowdown in (0, 0.05, 0.10, 0.20):
                    rows.append(
                        price(m, tables, max(expected, per_table), mode=mode, slowdown=slowdown)
                    )
    totals = []
    for mode in ("steady", "refill"):
        for margin in (0, 5, 10, 20):
            phases = [r for r in rows if r["mode"] == mode and r["slowdown_pct"] == margin]
            worst = [
                max((r for r in phases if r["stage"] == s), key=lambda r: r["price"]) for s in "ABC"
            ]
            run = sum(r["run_usd"] for r in worst)
            total = sum(r["price"] for r in worst)
            totals.append(
                dict(
                    mode=mode,
                    slowdown_pct=margin,
                    slow_stage_a=worst[0]["phase"],
                    tables=sum(r["tables"] for r in worst),
                    hours=sum(r["hours"] for r in worst),
                    sessions=sum(r["sessions"] for r in worst),
                    run_usd=run,
                    contingency_usd=total - run,
                    total_usd=total,
                    under_900=total <= 900,
                    under_1250=total <= 1250,
                )
            )
    out.mkdir(exist_ok=False, parents=True)
    for name, data in (("cost-fixed", totals), ("cost-stages", rows), ("cpu-demand", demand_rows)):
        report._write(out, name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.audit, args.schedule, args.out)

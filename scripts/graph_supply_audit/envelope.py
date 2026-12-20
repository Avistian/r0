"""What the exact proposed inventory would demand from one container.

Counts never change under stress. Compare continuous production with
a conservative cold refill between pairs of consecutive windows.
All monetary outputs are modeled. This command has no submission path.
"""

import argparse
import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

from graph_supply import campaign, demand, variable_pool

from . import exposure, report, training_cost

PHASES = ("contextA", "contextA2", "long25", "long60")
BASE_MODES = ("steady", "refill", "pair-A", "triple-A")
LINKED_WIDTHS = {"triple-all": 3, "6-3-3": 6, "12-3-3": 12}
MODES = (*BASE_MODES, *LINKED_WIDTHS)


def chain_width(stage, mode):
    """Later windows stay independent unless explicitly linked."""
    if mode in LINKED_WIDTHS:
        return LINKED_WIDTHS[mode] if stage == "A" else 3
    if stage == "A":
        return {"pair-A": 2, "triple-A": 3}.get(mode, 1)
    return 1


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


def account(m, intervals, *, mode):
    """Charge startup and refills without splitting a chain across sessions."""
    if mode not in MODES:
        raise ValueError("invalid refill policy")
    cold = m.packet_s - m.seconds
    start = max(180.0, cold)
    gap = 0 if mode == "steady" else cold
    sessions = 0
    current = 0
    refills = 0
    for train in intervals:
        if not train > 0 or start + train > training_cost.WINDOW:
            raise ValueError("one window exceeds a session")
        if not current or current + gap + train > training_cost.WINDOW:
            current = start + train
            sessions += 1
        else:
            current += gap + train
            refills += 1
    if not sessions:
        raise ValueError("no billable windows")
    return sessions, sessions * start, refills * gap


def price(m, tables, gflops, *, mode, slowdown, span=None):
    """Preserve worker time, charge a complete start even for a short last window."""
    span = m.tables if span is None else span
    if not (
        type(span) is int
        and 0 < span <= 40000
        and span % 200 == 0
        and type(tables) is int
        and 0 < tables <= campaign.TABLES
        and tables % 200 == 0
        and mode in MODES
        and 0 <= slowdown <= 1
        and 0 < gflops < math.inf
    ):
        raise ValueError("invalid training window estimate")
    # Keep the more expensive of the sampled work and proposed distribution.
    # Charge all work including stalls. An initially full buffer cannot give
    # a sustained rate above the workers' observed service capacity.
    unit = max(m.seconds / m.tables, 1 / m.ceiling) * max(1.0, gflops / m.gflops) * (1 + slowdown)
    size = span * chain_width(m.stage, mode)
    intervals = (min(tables - first, size) * unit for first in range(0, tables, size))
    sessions, setup_s, refill_s = account(m, intervals, mode=mode)
    windows = (tables + span - 1) // span
    work_s = tables * unit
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


def minimum_rate(m, tables, available, *, mode, span):
    """Minimum effective A rate after stalls, retries and slower work.

    The remaining allowance pays for A plus its share of contingency.
    This is a threshold, not a prediction that the learner can reach it.
    Keep the observed fixed overhead and charge the same session breaks.
    """
    if not 0 < available < math.inf or m.stage != "A":
        raise ValueError("invalid available Stage A budget")
    cold = m.packet_s - m.seconds
    # Invert the cost function with speed measured in delivered tables per
    # wall second. The explicit test for a 6-hour breach is independent of
    # the measured learner speed and is monotone under increasing rates.
    parts = chain_width(m.stage, mode)
    room = training_cost.WINDOW - max(180.0, cold)
    if room <= 0:
        raise ValueError("no available session time")

    def fits(rate):
        if rate * room < min(tables, parts * span):
            return False
        time = m.tables / rate
        proxy = replace(m, seconds=time, packet_s=time + cold, ceiling=rate)
        return (
            price(proxy, tables, m.gflops, mode=mode, slowdown=0, span=span)["price"] <= available
        )

    lo = 0.0
    hi = 1.0
    for _ in range(32):
        if fits(hi):
            break
        hi *= 2.0
    else:
        raise ValueError("fixed overhead exceeds available budget")
    for _ in range(45):
        candidate = (lo + hi) / 2
        if fits(candidate):
            hi = candidate
        else:
            lo = candidate
    return hi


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


def linked_measurement(root):
    """The measured clock covers two shorter windows in one allocation."""
    r = training_cost._index(root, "linked-summary")["linked"]
    packet = training_cost._index(root, "a100-packets")["linked"]
    cases = variable_pool.cases("linked")
    spec = cases[0]
    n = sum(c.count for c in cases)
    if not (
        int(r["tables"]) == n
        and r["recipe"] == spec.recipe
        and int(r["workers"]) == spec.workers
        and int(r["windows"]) == len(cases)
        and int(r["cores"]) == int(packet["affinity"])
        and r["stage"] == spec.stage
        and float(r["packet_s"]) == float(packet["wall_s"])
    ):
        raise ValueError("unmatched linked measurement")
    ceiling = n * spec.workers / float(r["proposal_wall_s"])
    if not math.isclose(ceiling, float(r["supply_ceiling_tables_s"]), rel_tol=1e-8):
        raise ValueError("unmatched worker ceiling")
    return Measurement(
        "linked",
        spec.stage,
        spec.workers,
        int(r["cores"]),
        int(r["memory_gib"]),
        n,
        float(r["seconds"]),
        float(packet["wall_s"]),
        ceiling,
        int(r["flops"]) / n / 1e9,
    )


def build(root, schedule, out, *, linked=False):
    with schedule.open() as stream:
        counts = list(csv.DictReader(stream))
    if [r["stage"] for r in counts] != list("ABC") or sum(
        int(r["tables"]) for r in counts
    ) != campaign.TABLES:
        raise ValueError("expected exact schedule")
    trials = list(load(root))
    if linked:
        trials = [linked_measurement(root), *(m for m in trials if m.stage != "A")]
    demand_rows = []
    rows = []
    for r in counts:
        stage = r["stage"]
        tables = int(r["tables"])
        per_table = int(r["flops"]) / tables / 1e9
        for m in trials:
            if stage != m.stage:
                continue
            spec = variable_pool.cases(m.phase)[0]
            if r.get("recipe") != spec.recipe:
                raise ValueError("unmeasured height recipe")
            if r.get("workers") != str(m.workers) or spec.workers != m.workers:
                raise ValueError("unmeasured worker count")
            span = (
                variable_pool.configuration("contextA").count if m.phase == "linked" else m.tables
            )
            if (tables + span - 1) // span != int(r["windows"]):
                raise ValueError("inconsistent window count")
            for target in (0.30, 0.50):
                demand_rows.append(demand_row(m, per_table, target))
            expected = exposure.expected(spec.recipe, exposure.CAPS[stage]) / 1e9
            for mode in BASE_MODES:
                for slowdown in (0, 0.05, 0.10, 0.20):
                    cost = price(
                        m, tables, max(expected, per_table), mode=mode, slowdown=slowdown, span=span
                    )
                    if linked:
                        cost.update(trial_tables=m.tables, modeled_window=span)
                    rows.append(cost)
    totals = []
    limits = []
    for mode in BASE_MODES:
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
            for budget in (900, 1250):
                a = worst[0]
                study = next(m for m in trials if m.phase == a["phase"])
                later = sum(r["price"] for r in worst[1:])
                threshold = minimum_rate(
                    study,
                    a["tables"],
                    budget - later,
                    mode=mode,
                    span=variable_pool.configuration("contextA").count,
                )
                effective = a["tables"] / a["work_s"]
                limits.append(
                    dict(
                        mode=mode,
                        slowdown_pct=margin,
                        phase=a["phase"],
                        budget_usd=budget,
                        later_stages_usd=later,
                        available_a_usd=budget - later,
                        required_tables_s=threshold,
                        effective_tables_s=effective,
                        headroom_pct=100 * (effective / threshold - 1),
                        budget_margin_usd=budget - total,
                    )
                )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "minimum-rate", limits)
    for name, data in (("cost-fixed", totals), ("cost-stages", rows), ("cpu-demand", demand_rows)):
        report._write(out, name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--linked",
        action="store_true",
        help="Extrapolate the paired C128 trial to the planned 40k windows",
    )
    args = parser.parse_args()
    build(args.audit, args.schedule, args.out, linked=args.linked)

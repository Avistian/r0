"""What 50 million accepted training tables would cost at measured live rates.

This module reads audited CSVs offline. It cannot reserve funds or start a run.
A and B and C get shares of dollars, never of table counts. A six-hour container
window is a planning choice. Charge the larger of measured startup and 180 s per
window. The planning rate retains all stalls, optimizer work and compilation in
the measured interval. It is also bounded by measured CPU work per worker, since
a one-time prefill is not evidence that the producers can keep up indefinitely.
"""

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

TARGET = 50_000_000
SHARES = {"A": 0.80, "B": 0.14, "C": 0.06}
RESERVE = 0.10
WINDOW = 6 * 3600


@dataclass(frozen=True)
class Rate:
    phase: str
    stage: str
    recipe: str
    cores: int
    memory_gib: int
    usd_s: float
    observed: float
    ceiling: float
    cold: float
    planning: float
    overhead_s: float
    draws: float
    wait_pct: float
    wait_floor_pct: float
    mfu_pct: float
    peak_gib: float


def unit_price(cores, memory_gib):
    """Entire reserved A100-80GB container per second, including idle resources."""
    return 0.000747 + cores * 0.0000131 + memory_gib * 0.00000222


def rate(r, *, packet_s):
    count = int(r["tables"])
    seconds = float(r["seconds"])
    workers, cores = int(r["workers"]), int(r["cores"])
    memory = int(r["memory_gib"])
    reuses = int(r["reused"])
    cpu = float(r["proposal_wall_s"]) + float(r["extra_wall_s"])
    observed = float(r["tables_s"])
    a = r["stage"] == "A"
    wait, mfu, peak = (float(r[k]) for k in ("wait_pct", "mfu_pct", "peak_gib"))
    if not (
        r["stage"] in SHARES
        and 0 < workers < cores <= 64
        and 0 < memory <= 128
        and 0 < seconds <= float(r["wall_s"]) <= packet_s < math.inf
        and 0 < cpu < math.inf
        and count > 0
        and count % 200 == 0
        and math.isclose(count / seconds, observed, rel_tol=1e-8)
        and 0 <= wait <= 100
        and 0 < mfu <= 100
        and 0 < peak <= 82
        and 0 <= reuses <= 3 * int(r["distinct_graphs"])
        and int(r["equal"]) == (count * 13 // 200 if a else 0)
        and int(r["equal"]) + int(r["distinct_graphs"]) + reuses == count
    ):
        raise ValueError("invalid trial rates or inventory")
    # Charge the entire hard allocation, even if measured usage is lower.
    usd_s = unit_price(cores, memory)
    ceiling = count * workers / cpu
    # After prefill drains, each second of worker capacity can keep the
    # learner busy for at most ceiling / observed * observed_busy seconds.
    # This optimistic floor ignores queue jitter, copies and dispatch.
    wait_floor = max(0.0, 100 - (100 - wait) * ceiling / observed)
    return Rate(
        r["phase"],
        r["stage"],
        r["recipe"],
        cores,
        memory,
        usd_s,
        observed,
        ceiling,
        count / packet_s,
        min(observed, ceiling),
        max(180.0, packet_s - seconds),
        reuses / count,
        wait,
        wait_floor,
        mfu,
        peak,
    )


def _allocate(r, usd, slowdown, mode):
    paid = usd / r.usd_s
    full, last = divmod(paid, WINDOW)
    if mode == "planning":
        cold = full * r.overhead_s + min(last, r.overhead_s)
        speed = r.planning
    elif mode == "packet":
        # Cold boot, shutdown and work are already included in the observed packet.
        cold = 0.0
        speed = r.cold
    else:
        raise ValueError("unknown cost mode")
    speed /= 1 + slowdown
    count = 200 * int(max(0.0, paid - cold) * speed / 200)
    equal = 13 * count // 200 if r.stage == "A" else 0
    extra = round(count * r.draws)
    return dict(
        stage=r.stage,
        phase=r.phase,
        allocated_usd=usd,
        usd_s=r.usd_s,
        hours=paid / 3600,
        cold_seconds=cold,
        rate=speed,
        tables=count,
        graphs=count - equal - extra,
        additional_draws=extra,
        equal=equal,
    )


def project(trials, usd, *, slowdown=0.0, mode="planning"):
    if not (
        {r.stage for r in trials} == set(SHARES)
        and (
            len({r.recipe for r in trials}) == 1
            or all(r.recipe == ("C1024" if r.stage == "A" else "C") for r in trials)
        )
        and len({r.phase for r in trials}) == len(trials)
        and 0 < usd < math.inf
        and 0 <= slowdown <= 1
    ):
        raise ValueError("need three measured stages from the same size law")
    stages = []
    for stage, share in SHARES.items():
        choices = [
            _allocate(r, usd * (1 - RESERVE) * share, slowdown, mode)
            for r in trials
            if r.stage == stage
        ]
        # Never pick the best of multiple confirmations.
        stages.append(min(choices, key=lambda a: a["tables"]))
    totals = {
        k: sum(r[k] for r in stages)
        for k in ("hours", "tables", "graphs", "additional_draws", "equal")
    }
    fits = totals["tables"] >= TARGET
    observed_wait = all(r.wait_pct < 5 for r in trials)
    wait = observed_wait and all(r.wait_floor_pct < 5 for r in trials)
    mfu = all(r.mfu_pct >= 30 for r in trials)
    memory = all(r.peak_gib <= 72 for r in trials)
    return stages, dict(
        usd=usd,
        mode=mode,
        slowdown_pct=100 * slowdown,
        reserved_usd=usd * RESERVE,
        **totals,
        scheduled_limit=min(TARGET, totals["tables"]),
        within_budget=fits,
        observed_wait_passed=observed_wait,
        wait_passed=wait,
        mfu_passed=mfu,
        peak_passed=memory,
        qualified=fits and wait and mfu and memory,
    )


def minimum(trials, **options):
    """Minimum whole dollars under the same rounding, reserve and restart policy."""
    low, high = 0, 1000
    while not project(trials, high, **options)[1]["within_budget"]:
        if high >= 100_000_000:
            raise ValueError("rates too low for projection")
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if project(trials, mid, **options)[1]["within_budget"]:
            high = mid
        else:
            low = mid
    return high


def _index(root, name):
    with (root / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    lookup = {r["phase"]: r for r in rows}
    if not rows or len(lookup) != len(rows):
        raise ValueError("duplicate or missing trial")
    return lookup


def build(root, out, phases):
    from .report import _write

    packets = _index(root, "a100-packets")
    records = _index(root, "variable")
    samples = []
    for phase in phases:
        packet = packets[phase]
        if int(packet["affinity"]) != int(records[phase]["cores"]):
            raise ValueError("incorrect price for observed host")
        samples.append(rate(records[phase], packet_s=float(packet["wall_s"])))
    budgets = []
    calendar = []
    for mode in ("planning", "packet"):
        for margin in (0.0, 0.05, 0.10, 0.20) if mode == "planning" else (0.0,):
            settings = dict(mode=mode, slowdown=margin)
            cost = minimum(samples, **settings)
            for usd in (900, 1250):
                rows, total = project(samples, usd, **settings)
                budgets.append(dict(**total, minimum_usd=cost))
                if not margin:
                    calendar.extend(dict(usd=usd, mode=mode, **r) for r in rows)
    out.mkdir(parents=True, exist_ok=False)
    _write(out, "rates", [asdict(r) for r in samples])
    _write(out, "plans", budgets)
    _write(out, "calendar", calendar)
    return budgets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("phases", nargs="+")
    args = p.parse_args()
    for estimate in build(args.audit, args.out, args.phases):
        print(estimate)

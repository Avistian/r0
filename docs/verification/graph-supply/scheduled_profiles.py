"""Audit new GPU profile settings and local selection logs without contacting a provider."""

import argparse
import gzip
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from graph_supply import gpu_budget, relay, session_inventory, variable_pool
from graph_supply_audit import linked
from height_cost import check, read, write


def summary(phase, windows):
    limits = gpu_budget.resources(phase)
    cost = gpu_budget.maximum_usd(phase)
    cases = variable_pool.cases(phase)
    spec = cases[0]
    series = relay.Series(cases)
    check(
        len(cases) == 2
        and 0 < cost < Decimal(2)
        and limits["max_containers"] == 1
        and limits["cpu"][1] <= 64
        and limits["retries"] == 0
        and limits["single_use_containers"]
        and limits["block_network"],
        "unbounded profile",
    )
    check(gpu_budget.optimizer(phase) == "adamw-fused", "unverified optimizer")
    if spec.stage != "A":
        stage = session_inventory.Inventory([r for r in windows if r["stage"] == spec.stage])
        stage.verify(0, series)
    else:
        check(series.total == 20_000 and spec.count == 10_000, "expected two diagnostic cycles")
    counts = Counter()
    for c in cases:
        for i in range(c.count):
            group, k, tag = c.role(i)
            counts["equal"] += group == "equal"
            counts["typed_binary"] += group == "typed" and k == 2
            counts["rare"] += tag == "rare"
    caps = []
    for g in series.groups:
        n, f, b = g.rows, g.width, len(g.slots)
        q = spec.schedule(g).balanced()
        check(q.batch == b and n * b * (4 * f + 8) <= spec.page_bytes, "outside staging envelope")
        caps.append(q.peak_gib)
    return dict(
        phase=phase,
        stage=spec.stage,
        measured=False,
        cpu=limits["cpu"][1],
        memory_gib=limits["memory"][1] // 1024,
        timeout_s=limits["timeout"],
        maximum_usd=str(cost),
        workers=spec.workers,
        pages=spec.pages,
        buffer_gib=spec.pages * spec.page_bytes / (1 << 30),
        first_seed=spec.seed,
        first_offset=spec.offset,
        windows=len(cases),
        tables=series.total,
        groups=len(caps),
        max_predicted_gib=max(caps),
        exceeds_estimate=sum(p > 72 for p in caps),
        **counts,
    )


def receipt(stage, trace, expected):
    case = variable_pool.cases("schedule" + stage)[0]
    costs = Counter()
    attempts = []
    extras = []

    def flush():
        costs.update(linked.policies(case, attempts, extras))
        attempts.clear()
        extras.clear()

    with gzip.open(trace) as f:
        for r in map(json.loads, f):
            if r["section"] not in ("attempt", "extra-attempt"):
                continue
            extra = r["section"] == "extra-attempt"
            costs["delivered"] += not extra and r["status"] == "accepted"
            costs["refusals"] += not extra and r["status"] == "refused"
            costs["extra"] += extra
            (extras if extra else attempts).append(r)
            if len(attempts) + len(extras) >= 4096:
                flush()
    flush()
    check(costs["delivered"] == expected, "incorrect accepted slot count")
    return dict(
        stage=stage,
        **{
            k: costs[k]
            for k in (
                "delivered",
                "refusals",
                "extra",
                "screen_simple",
                "screen_two_level",
                "screen_checked",
            )
        },
    )


def verify(plan, out, control=None, b=None, c=None):
    rows = list(map(json.loads, (plan / "windows.jsonl").read_bytes().splitlines()))
    checks = [summary(phase, rows) for phase in gpu_budget.SCHEDULE]
    out.mkdir()
    write(out, "scheduled-profiles", checks)
    if control:
        records = [receipt("A", control / "supply.jsonl.gz", 120000)]
        for k, key in (("simple", "screen_simple"), ("two_level", "screen_two_level")):
            check(
                sum(int(r[k]) for r in read(control, "screened-cost")) == records[0][key],
                "wrong screen total",
            )
        for stage, src, expected in (("B", b, 7200), ("C", c, 3600)):
            if src:
                records.append(receipt(stage, src / "supply.jsonl.gz", expected))
        write(out, "scheduled-decisions", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "out", "control", "b", "c"):
        p.add_argument("--" + key, type=Path, required=key in ("plan", "out"))
    verify(**vars(p.parse_args()))

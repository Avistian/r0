"""Independently recompute 90 Stage A prices from the retained duration ceilings.

Pass the screened plan and the directory of published receipts. This checks
both pricing and queue arithmetic. It does not rerun the producer simulation.
"""

import csv
import hashlib
import itertools
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

PLAN = "20ee3bd8d93525f772e7bd11a4215c208c934dc4bfbd5f6a3779c5a1037c16cd"
GRID = tuple(itertools.product(("budget", "cpu20"), (52, 54, 56, 62, 64), (3, 6, 12)))


def need(ok, what):
    if not ok:
        raise ValueError(what)


def same(a, b):
    # Input and output have both been rounded for display.
    need(abs(Q(a) - b) <= max(Q("3e-6"), abs(b) * Q("1e-8")), (a, float(b)))


def read(folder, name):
    with (folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def classify(rows, field, expected):
    order = {}
    for r in rows:
        index = (r["scenario"], int(r["cores"]), int(r["depth"]), r[field])
        need(index not in order, "repeated row")
        order[index] = r
    need(set(order) == {(*k, f) for k in GRID for f in expected}, "incorrect grid")
    return order


def cost(weights, period, depth, refill, cores):
    paid = 0
    start = max(180, refill)
    remaining = 0
    sessions = 0
    for i in range(0, len(weights), depth):
        block = sum(weights[i : i + depth]) * period
        if remaining < block + refill:
            overhead = start
            sessions += 1
            remaining = 21600
        else:
            overhead = refill
        remaining -= block + overhead
        need(remaining >= 0, "session too long")
        paid += block + overhead
    rate = Q(74700 + 1310 * cores + 222 * 48, 100000000)
    return dict(
        sessions=sessions,
        setup_s=sessions * start,
        refill_s=paid - sum(weights) * period - sessions * start,
        work_s=sum(weights) * period,
        net_tables_s=Q(49_057_200, paid),
        a_usd=paid * rate / Q("0.90"),
        left_1250=1250 - paid * rate / Q("0.90"),
    )


def audit(plan, folder, rows):
    raw = plan.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PLAN, "unexpected plan")
    windows = [w for w in map(json.loads, raw.splitlines()) if w["stage"] == "A"]
    need(
        len(windows) == 1227 and sum(w["tables"] for w in windows) == 49_057_200, "wrong positions"
    )
    (ref,) = read(folder, "linked-summary")
    need(
        ref["phase"] == "linked" and int(ref["tables"]) == 12_000 and int(ref["memory_gib"]) == 48,
        "unexpected device",
    )
    (wall,) = [Q(r["wall_s"]) for r in read(folder, "a100-packets") if r["phase"] == "linked"]
    base = Q(ref["seconds"])
    pace = base * (1 - Q(ref["wait_pct"]) / 100)
    warm = Q(read(folder, "queue-inputs")[0]["pace"])
    weight = [
        max(Q(w[k], int(ref[k])) for k in ("tables", "groups", "cells", "flops")) for w in windows
    ]
    records = classify(read(rows, "refill-wait"), "rate", ("charged", "warm"))
    prices = classify(read(rows, "refill-prices"), "slowdown_pct", ("0", "10", "20"))
    for name, n, d in GRID:
        for clock in ("charged", "warm"):
            r = records[name, n, d, clock]
            seconds = Q(r["max_seconds_per_12k"])
            need(seconds > 0 and Q(r["ceiling"]) > 0 and Q(r["max_setup_s"]) >= 0, "bad duration")
            active = pace if clock == "charged" else pace / warm
            # Duration includes the one-percent jitter allowance.
            same(r["worst_wait_pct"], 100 * (1 - active / seconds))
            need(0 <= Q(r["best_wait_pct"]) <= Q(r["worst_wait_pct"]) < 100, "bad wait")
            need(seconds * Q(r["ceiling"]) * Q(".99") >= Q("11999.99998"), "too fast for supply")

        def peak(clock, k, name=name, n=n, d=d):
            return max(Q(records[name, n, i, clock][k]) for i in (3, 6, 12) if i <= d)

        nominal = max(
            base, Q(ref["proposal_wall_s"]) / (n - 3), peak("charged", "max_seconds_per_12k")
        )
        fill = max(wall - base, peak("charged", "max_setup_s"))
        for pct in (0, 10, 20):
            r = prices[name, n, d, str(pct)]
            same(r["wait_pct"], peak("charged", "worst_wait_pct"))
            same(r["warm_wait_pct"], peak("warm", "worst_wait_pct"))
            trial = cost(weight, nominal * Q(100 + pct, 100), d, fill, n)
            for k, v in trial.items():
                same(r[k], v)
    print(f"Checked {len(records)} rate summaries and {len(prices)} Stage A charges")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

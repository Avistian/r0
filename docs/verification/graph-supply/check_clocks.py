"""Audit the A100-clock sensitivity without importing the simulator.

Check the ordered plan, worker-rate and wait identities and redo the full
price for each trial, retaining 10% of gross cost for contingencies.
"""

import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

from check_refills import PLAN, cost, need, read, same

HOSTS = {
    # Explicit, even, inclusive ranges or isolated hosts.
    ("budget", 0): (52, 54, 56, 60, 62, 64),
    ("budget", 10): (48, 50, 52, 54, 56, 58, 60, 64),
    ("budget", 20): (44, 46, 48, 50, 52, 54, 56, 64),
    ("cpu20", 0): (54, 56, 60, 62, 64),
    ("cpu20", 10): (54, 56, 58, 60, 62, 64),
    ("cpu20", 20): (52, 54, 56, 60, 62, 64),
}


def audit(plan, folder, rates):
    raw = plan.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PLAN, "wrong inventory")
    windows = [w for w in map(json.loads, raw.splitlines()) if w["stage"] == "A"]
    (linked,) = read(folder, "linked-summary")
    (mix,) = read(folder, "queue-inputs")
    (wall,) = [Q(r["wall_s"]) for r in read(folder, "a100-packets") if r["phase"] == "linked"]
    need(int(linked["tables"]) == 12000 and len(windows) == 1227, "changed reference size")
    weights = [
        max(Q(w[k], int(linked[k])) for k in ("tables", "groups", "cells", "flops"))
        for w in windows
    ]
    base = Q(linked["seconds"])
    fraction = 1 - Q(linked["wait_pct"]) / 100
    need(0 < fraction <= 1 and Q(mix["pace"]) > 1, "invalid learner clock")
    work = max(Q(mix["service"]) / 10, Q(linked["proposal_wall_s"]) * Q(mix["floor"]))
    anchors = {
        (r["scenario"], int(r["cores"])): r
        for r in read(folder, "refill-prices")
        if int(r["depth"]) == 12 and Q(r["slowdown_pct"]) == 0
    }
    records = {}
    for r in read(rates, "independent-clocks"):
        scenario, pct, n = r["scenario"], int(r["learner_extra_pct"]), int(r["cores"])
        key = (scenario, pct, n)
        need(
            key not in records and n in HOSTS.get((scenario, pct), ()), "duplicate or unknown clock"
        )
        records[key] = r
        need(r["linear"] == str(n > 56), "wrong extrapolation label")
        floor = base * Q(100 + pct, 100)
        same(r["measured_floor_s"], floor)
        capacity = 12000 * (n - 3) / (work * (Q("1.2") if scenario == "cpu20" else 1))
        same(r["ceiling"], capacity)
        for time, field, active in (
            ("charged_s", "wait_pct", floor * fraction),
            ("warm_s", "warm_wait_pct", floor * fraction / Q(mix["pace"])),
        ):
            duration = Q(r[time])
            need(duration * capacity * Q(".99") >= Q("11999.99998"), "service charge missing")
            need(0 <= Q(r[field]) < 100, "bad exposed wait")
            same(r[field], 100 * (1 - active / duration))
        start = Q(r["fill_s"])
        need(start + Q("0.000001") >= wall - base, "missing prefill")
        duration = max(floor, Q(r["charged_s"]), Q(linked["proposal_wall_s"]) / (n - 3))
        bill = cost(weights, duration, 12, start, n)
        for field, value in bill.items():
            if field != "left_1250":
                same(r[field], value)
        if pct == 0 and (scenario, n) in anchors:
            for field in (
                "a_usd",
                "wait_pct",
                "warm_wait_pct",
                "sessions",
                "work_s",
                "setup_s",
                "refill_s",
            ):
                same(r[field], Q(anchors[scenario, n][field]))
    need(len(records) == sum(map(len, HOSTS.values())), "missing trial")
    print(f"Verified {len(records)} independently priced clocks across {len(windows)} windows")
    return records


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

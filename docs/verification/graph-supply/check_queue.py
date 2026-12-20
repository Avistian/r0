"""Independently price 90 cases at both settings from rounded, local receipts.

Use exact fractions after reading the CSV inputs. The 10-digit published
times can change derived waits by 1.5e-7 percentage points. Dollar
differences close to zero allow an absolute error of three millionths.
"""

import csv
import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

if __name__ != "__main__" or not __debug__ or len(sys.argv) != 3:
    raise SystemExit(
        "use python check_queue.py original_windows.jsonl receipt_directory, without -O"
    )
planfile, root = map(Path, sys.argv[1:])
assert (
    hashlib.sha256(planfile.read_bytes()).hexdigest()
    == "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a"
)
windows = list(map(json.loads, planfile.open()))
assert sum(w["tables"] for w in windows) == 50000000


def read(name):
    with (root / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def close(x, y, abs_tol="1e-8"):
    e = abs(Q(x) - y)
    assert e <= max(abs(y) * Q("1e-8"), Q(abs_tol)), (x, float(y), float(e))


cases = {r["phase"]: r for name in ["variable", "linked-summary"] for r in read(name)}
packets = {r["phase"]: r for r in read("a100-packets")}


def stage_bill(s, cores, depth, stress, active):
    row = cases[dict(A="linked", B="long25", C="long60")[s]]
    count = int(row["tables"])
    base_time = Q(row["seconds"])
    refill = Q(packets[row["phase"]]["wall_s"]) - base_time
    effective = cores - 3 if s == "A" else int(row["workers"])
    worker = Q(row["proposal_wall_s"]) / effective
    timed = max(base_time, worker)
    if s == "A":
        refill = max(refill, Q(active["startup_s"]))
        factor = Q(count, 120000)
        timed = max(
            timed,
            Q(active["service_s"]) * factor / effective,
            Q(active["elapsed_s"]) * factor / Q(".99"),
        )
    timed *= 1 + stress / 100
    reserve = max(180, refill)

    def scale(r):
        return max(Q(r[k], int(row[k])) for k in ["groups", "cells", "flops", "tables"])

    unit = [scale(r) * timed for r in windows if r["stage"] == s]
    totals = []
    for i in range(0, len(unit), depth):
        block = sum(unit[i : i + depth])
        if totals and totals[-1] + refill + block <= 21600:
            totals[-1] += refill + block
        else:
            totals.append(reserve + block)
    assert max(totals) <= 21600
    rate = Q("0.000747") + cores * Q("0.0000131") + 48 * Q("0.00000222")
    startup = len(totals) * reserve
    return (
        sum(totals) * rate / Q("0.9"),
        rate,
        sum(totals),
        startup,
        sum(totals) - sum(unit) - startup,
        len(totals),
    )


local = {r["trial"]: r for r in read("queue-controls")}
assert len(local) == 5
assert all(int(v["delivered"]) == 10000 for v in local.values())


def ratio(i, j):
    return max(1, *(Q(local[i][k]) / Q(local[j][k]) for k in ["service_s", "cpu_s"]))


measured = max(ratio(i, "control") for i in ("original", "replay"))
[q] = read("replacement-cost")
extra = (Q(q["base_cpu_s"]) + Q(q["checks_cpu_s"]) + Q(q["redraw_cpu_s"])) / Q(q["base_cpu_s"])
bound = max(
    max(ratio("inline", j), ratio(i, j) * extra)
    for j in ("control", "control2")
    for i in ("original", "replay")
)
[g] = read("queue-inputs")
close(g["mask"], measured)
close(g["addition"], extra)
close(g["floor"], bound)
counts = [int(g[k]) for k in ["trace_graphs", "trace_reused", "trace_equal"]]
assert sum(counts) == 120000
assert counts[2] == 7800
assert counts[1] <= counts[0] * 3
projected = round(Q(counts[0] * 49057200, 120000)) + 942800
assert int(g["projected_graphs"]) == projected
assert int(g["projected_equal"]) == Q(49057200 * 13, 200)
assert int(g["projected_reused"]) + projected + int(g["projected_equal"]) == 50000000
print("recomputed host surcharge", float(bound), "draws", counts, projected)
base = Q(cases["linked"]["proposal_wall_s"]) * 10
rates = {}
for row in read("queue-rates"):
    label = row["scenario"]
    cores = int(row["cores"])
    key = label, cores, row["rate"]
    assert key not in rates
    rates[key] = row
    floor = {
        "trace": 1,
        "pilot": measured * extra,
        "budget": bound,
        "cpu10": bound,
        "cpu20": bound,
    }[label]
    mult = {"cpu10": Q("1.1"), "cpu20": Q("1.2")}.get(label, 1)
    factor = max(1, base * floor / Q(g["service"])) * mult
    close(row["factor"], factor)
    active = Q(row["active_s"])
    elapsed = Q(row["elapsed_s"])
    close(row["queue_wait_pct"], 100 * (1 - active / elapsed), "1.5e-7")
    close(row["jitter_pct"], 1)
    close(row["wait_pct"], 100 - 99 * active / elapsed, "1.5e-7")
    close(row["ceiling"], (cores - 3) * 120000 / max(base, Q(row["service_s"])))
assert set(rates) == {
    (s, c, t)
    for s in ("budget", "trace", "pilot", "cpu10", "cpu20")
    for c in (44, 48, 50, 52, 54, 56)
    for t in ("charged", "warm")
}
checked = set()
for r in read("queue-price"):
    s = Q(r["slowdown_pct"])
    k = (r["scenario"], int(r["cores"]), s)
    assert k not in checked
    checked.add(k)
    total = small = 0
    run = rates[k[0], k[1], "charged"]
    for stage in "ABC":
        a = stage == "A"
        depth = 3 if a else 1
        cost, price, charged, setup, fill, sessions = stage_bill(
            stage, k[1] if a else 24, depth, s, run
        )
        if a:
            early = cost
            stage_dollars = price
            close(r["net_a_tables_s"], Q(49057200) / charged)
            close(r["a_setup_s"], setup)
            close(r["a_refills_s"], fill)
            assert int(r["a_sessions"]) == sessions
            small += cost
        else:
            small += stage_bill(stage, 20 if stage == "B" else 16, depth, s, run)[0]
        close(r[stage.lower() + "_usd"], cost)
        total += cost
    close(r["total_usd"], total)
    close(r["smaller_host_usd"], small)
    close(r["margin_1250"], 1250 - total, "3e-6")
    close(
        r["minimum_net_a_tables_s_1250"],
        49057200 * stage_dollars / Q("0.9") / (1250 - (total - early)),
    )
assert checked == {(s, c, a) for s, c, t in rates for a in (0, 10, 20)}
print(
    "exact rational check matched",
    len(checked),
    "scenarios at both host settings for all",
    len(windows),
    "windows",
)

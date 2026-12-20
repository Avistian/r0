"""Reprice each schedule scenario with rational arithmetic and no project imports.

Run with Python 3.12 and the path to the regenerated windows.jsonl.
The CSV extracts live beside this file, or in the second argument.
This checker never opens a cloud connection.
"""

import csv
import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

PLAN = "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a"
TRIAL = dict(A="linked", B="long25", C="long60")
USD = Q("0.90")
LIMIT = 1250


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(x, y):
    # Input and output clocks have been rounded to ten significant digits.
    require(abs(Q(x) - y) <= max(abs(y) * Q("1e-8"), Q("0.000003")), (x, float(y)))


def prices(schedule, root, *, balanced=False):
    prefix = "balanced-" if balanced else ""

    def read(name):
        with (root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    raw = schedule.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PLAN, "different plan")
    windows = list(map(json.loads, raw.splitlines()))
    require(
        len(windows) == 1671 and sum(w["tables"] for w in windows) == 50_000_000, "wrong inventory"
    )
    packets = {r["phase"]: r for r in read("a100-packets")}
    live = {r["phase"]: r for table in ("linked-summary", "variable") for r in read(table)}
    totals = {}
    for stage, trial in TRIAL.items():
        ref = live[trial]
        require(int(ref["memory_gib"]) == 48, "unexpected host")
        units = [
            max(Q(w[k], int(ref[k])) for k in ("tables", "groups", "cells", "flops"))
            for w in windows
            if w["stage"] == stage
        ]
        totals[stage] = [sum(units[i : i + 3]) for i in range(0, len(units), 3)]
    require(sum(map(len, totals.values())) == 558, "wrong chain count")

    def bill(stage, cores, penalty, active, setup):
        rate = Q(".000747") + cores * Q(".0000131") + 48 * Q(".00000222")
        cold = max(180, setup)
        total = 0
        used = 0
        for units in totals[stage]:
            run = units * active * (1 + penalty / 100)
            if not used or used + setup + run > 21600:
                total += used
                used = cold + run
            else:
                used += setup + run
            require(used <= 21600, "session too long")
        return (total + used) * rate / USD, total + used, rate

    def first(row):
        ref = live["linked"]
        baseline = Q(ref["seconds"])
        setup = max(Q(packets["linked"]["wall_s"]) - baseline, Q(row["startup_s"]))
        workers = int(row["cores"]) - 3
        work = max(Q(ref["proposal_wall_s"]) * 10, Q(row["service_s"]))
        limit = Q(120000 * workers) / work
        close(row["ceiling"], limit)
        exposed = max(Q(row["elapsed_s"]), work / workers)
        seconds = max(baseline, exposed / Q("9.9"))
        loss = 100 - 99 * Q(row["active_s"]) / exposed
        return seconds, setup, loss

    def later(stage, ratio, pages):
        trial = TRIAL[stage]
        ref = live[trial]
        original = Q(ref["seconds"])
        target = Q(ref["flops"]) / (3120000000000 * original)
        rows = [
            r
            for r in read(prefix + stage.lower() + "-long-depth")
            if int(r["pages"]) == pages
            and 0 < Q(r["target_pct"]) < 30
            and Q(r["service_stress"]) == ratio
        ]
        require(
            len(rows) == 4
            and {r["workload"] for r in rows} == {"measured", "initial", "heavy", "tail"},
            "missing long trace",
        )
        for r in rows:
            require(r["stage"] == stage and r["workers"] == ref["workers"], "wrong resource count")
            close(r["target_pct"], target)
            close(r["buffer_gib"], Q((104 if stage == "B" else 240) * pages, 1024))
        setup = max(Q(packets[trial]["wall_s"]) - original, *(Q(r["startup_s"]) for r in rows))
        loss = 1 + Q(".99") * max(Q(r[k]) for r in rows for k in ("floor_pct", "wait_pct"))
        return (
            max(original * 100 / (100 - loss), Q(ref["proposal_wall_s"]) / int(ref["workers"])),
            setup,
            loss,
        )

    policy = "graph-supply-long-balance-v1" if balanced else "natural"
    for name in "bc":
        sources = read(prefix + name + "-long-inputs")
        require(
            [r["balance"] for r in sources] == ["natural", policy, policy, policy],
            "changed balance source",
        )
        require(
            [r["workload"] for r in sources] == ["measured", "initial", "heavy", "tail"],
            "different windows",
        )
        require(len({r["sha256"] for r in sources}) == 4, "repeated long trace")
    rates = read("queue-rates")
    early = {(r["scenario"], int(r["cores"]), r["rate"]): first(r) for r in rates}
    require(len(rates) == len(early) == 60, "wrong early trace count")
    others = {(s, f, n): later(s, f, n) for s in "BC" for f in (1, Q("1.2")) for n in (16, 48)}
    checked = set()
    for r in read(prefix + "schedule-cost") + read(prefix + "deeper-schedule-cost"):
        require(r["balanced"] == str(balanced), "different balance policy")
        pages = int(r["long_pages"])
        scenario, cores, delay = r["scenario"], int(r["cores"]), Q(r["slowdown_pct"])
        key = scenario, cores, delay, pages
        require(key not in checked and delay in (0, 10, 20), "bad sensitivity")
        checked.add(key)
        strain = Q("1.2") if scenario in ("cpu10", "cpu20") else 1
        sec = total = reduced = 0
        losses = []
        for s in "ABC":
            active, setup, loss = (
                early[scenario, cores, "charged"] if s == "A" else others[s, strain, pages]
            )
            close(r[s.lower() + "_wait_pct"], loss)
            losses.append(loss)
            cost, duration, rate = bill(s, cores if s == "A" else 24, delay, active, setup)
            close(r[s.lower() + "_usd"], cost)
            total += cost
            sec += duration
            if s == "A":
                first_cost, first_rate = cost, rate
                close(r["net_a_tables_s"], Q(49057200) / duration)
                reduced += cost
            else:
                reduced += bill(s, 20 if s == "B" else 16, delay, active, setup)[0]
        warm = early[scenario, cores, "warm"][2]
        close(r["warm_wait_pct"], warm)
        close(r["total_usd"], total)
        close(r["reduced_usd"], reduced)
        close(r["hours"], sec / 3600)
        close(r["margin"], LIMIT - total)
        close(r["minimum_a_tables_s"], 49057200 * first_rate / (USD * (LIMIT - total + first_cost)))
        for tag, dollars, times in (
            ("", total, losses),
            ("warm_", total, [warm, *losses[1:]]),
            ("reduced_", reduced, losses),
        ):
            require(
                r[tag + "within_cost_and_wait"] == str(dollars <= LIMIT and max(times) < 5),
                (key, tag),
            )
    require(len(checked) == 180, "incomplete prices")
    print(f"Verified 180 {policy} prices, both host sizes and wait decisions across 1,671 windows.")


if __name__ == "__main__":
    for alternative in (False, True):
        prices(
            Path(sys.argv[1]),
            Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent,
            balanced=alternative,
        )

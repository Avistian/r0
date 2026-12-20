"""Compare planned exposure, unbatched useful work, and sustained worker demand.

Run on the unmodified learner profile and the version that made the trace.
The height alternatives are offline calculations. No optimizer or cloud.
"""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from graph_supply import demand
from graph_supply_audit import contexts, size_law, soak, worker_cost


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
            )


def heights(sizes, lower):
    if lower is None:
        return size_law.heights("C128M6", 4096)
    cdf = np.log(np.clip(sizes + 0.5, lower, 4096) / lower) / math.log(4096 / lower)
    return np.diff(cdf, prepend=0.0)


def work(n, p, f, w, mix):
    use = p > 0
    check(math.isclose(float(p.sum()), 1) and not (p < 0).any(), "invalid height law")
    by_task = [size_law.work(n[use], p[use], f, w, c) for c in (True, False)]
    return 3 * (mix * by_task[0] + (1 - mix) * by_task[1])


def grid(audit):
    n = np.arange(4097)
    f = np.arange(513)
    w = size_law.widths("C128M6")
    packets = {r["phase"]: r for r in read(audit, "a100-packets")}
    trials = {r["phase"]: r for r in read(audit, "variable")}
    (linked,) = read(audit, "linked-summary")
    trials["linked"] = linked
    tail = 0.0
    for phase, num in (("long25", 822400), ("long60", 120400)):
        t = trials[phase]
        check((t["cores"], t["memory_gib"]) == ("24", "48"), "wrong long host")
        tail += num * float(packets[phase]["wall_s"]) / int(t["tables"]) * 0.00116796 / 0.90
    check((linked["cores"], linked["memory_gib"]) == ("56", "48"), "wrong short host")
    for low in (None, 512, 1024):
        p = heights(n, low)
        ops = work(n, p, f, w, 32706438 / 49057200)
        for utilization in (float(linked["mfu_pct"]), 30.0, 50.0):
            rate = demand.PEAK * utilization / 100 / ops
            charge = 49057200 / rate * 0.00158716 / 0.90
            yield dict(
                height_law="C128M6" if low is None else f"log-{low}-4096",
                mean_rows=float(p @ n),
                mean_features=float(w @ f),
                ge1024=float(p[1024:].sum()),
                gflops=ops / 1e9,
                mfu_pct=utilization,
                tables_s=rate,
                max_worker_s_per_table_56=53 / (0.95 * rate),
                max_worker_s_per_table_64=61 / (0.95 * rate),
                phase_a_no_overhead_usd=charge,
                later_worker_usd=tail,
                combined_no_a_overhead_usd=tail + charge,
            )


def demand_rows(series, plan, trace, weights):
    costs = defaultdict(Counter)
    delivered = set()
    with gzip.open(trace) as f:
        for r in map(json.loads, f):
            if r["section"] not in ("attempt", "extra-attempt"):
                continue
            gid = r["gid"]
            group = series.groups[gid]
            ok = r["status"] == "accepted"
            extra = r["section"] == "extra-attempt"
            check(
                (r["rows"], r["width"]) == (group.rows, group.width) and r["slot"] in group.slots,
                "wrong shape",
            )
            check(ok or r["status"] == "refused" and r["reason"], "unexpected proposal")
            if ok and not extra:
                key = gid, r["slot"]
                check(key not in delivered, "duplicate delivery")
                delivered.add(key)
            cpu = r["cpu"]
            costs[gid].update(
                dict(
                    attempts=1,
                    used=int(ok and not extra),
                    refused=int(not ok),
                    surplus=int(ok and extra),
                    local_cpu_s=cpu,
                    scaled_service_s=cpu * weights[worker_cost.role(r)],
                )
            )
    totals = defaultdict(Counter)
    checks = Counter()
    for gid, g in enumerate(series.groups):
        n, w, b = g.rows, g.width, len(g.slots)
        index = series.index(gid)
        case = series.cases[index]
        labels = {bool(case.role(s)[1]) for s in g.slots}
        check(len(labels) == 1 and b == costs[gid]["used"], "partial or heterogeneous batch")
        cls = labels.pop()
        count = 3 * demand.batch_forward_flops(
            n, w, demand.context_size(n), cls, b, case.schedule(g).balanced().options()["schedule"]
        )
        checks[index] += count
        costs[gid].update(
            dict(
                groups=1,
                rows=n * b,
                columns=w * b,
                classification=b * int(cls),
                work=count,
                at_512=b * int(w == 512),
                wide=b * int(w >= 128),
            )
        )
        for key in (
            "all",
            "below-1024" if n < 1024 else "at-least-1024",
            "under-512" if n < 512 else "at-least-512",
        ):
            totals[key].update(costs[gid])
    check(
        [checks[i] for i in range(len(plan))] == [r["flops"] for r in plan], "unmatched batch work"
    )
    for name, row in sorted(totals.items()):
        n = row["used"]
        ceiling = 61 * n / row["scaled_service_s"]
        ops = row["work"] / n
        rate = demand.PEAK * 0.30 / ops
        yield dict(
            height=name,
            **row,
            mean_rows=row["rows"] / n,
            mean_features=row["columns"] / n,
            gflops=ops / 1e9,
            service_per_table=row["scaled_service_s"] / n,
            ceiling_61=ceiling,
            demand_30=rate,
            demand_50=rate * 5 / 3,
            wait_floor_30=max(0.0, 100 * (1 - ceiling / rate)),
            wait_floor_50=max(0.0, 100 * (1 - 0.6 * ceiling / rate)),
        )


def run(audit, plan, trace, fit, out):
    (info,) = read(fit, "fit-receipt")
    check(
        contexts.digest(trace) == info["trace"] and contexts.digest(plan) == info["plan"],
        "unmatched clock receipt",
    )
    records = list(map(json.loads, plan.read_bytes().splitlines()[:3]))
    source = soak.validate(records, 5, 96, recipe=info["recipe"])
    check(len(source.groups) == int(info["groups"]) == 940, "wrong triple")
    weights = {r["group"]: float(r["ratio"]) for r in read(fit, "host-ratios")}
    rows = list(demand_rows(source, records, trace, weights))
    alternative = list(grid(audit))
    out.mkdir(exist_ok=False)
    write(out, "height-cost", alternative)
    write(out, "height-supply", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "plan", "trace", "fit", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(**vars(parser.parse_args()))

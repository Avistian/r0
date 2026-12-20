"""Evaluate alternate CPU allocations using two independent clocks.

Use the 48-page long-stage sensitivity and reduced 20/16-core hosts. Never
select a configuration that would need more than one 64-core container.
Cost and wait options are separate from MFU and accuracy qualification.
"""

import csv
import sys
from fractions import Fraction as Q
from pathlib import Path

import check_clocks
import check_prices
from check_refills import need, read


def tail(rows):
    observed = {}
    seen = set()
    for r in rows:
        mode = r["scenario"]
        cpu = int(r["cores"])
        delay = int(Q(r["slowdown_pct"]))
        key = mode, delay, cpu
        need(key not in seen and delay in (0, 10, 20), "duplicate schedule or invalid timing")
        seen.add(key)
        charge = Q(r["reduced_usd"]) - Q(r["a_usd"])
        wait = max(Q(r[k + "_wait_pct"]) for k in ("b", "c"))
        need(0 < charge < 1250 and 0 <= wait < 100, "invalid later figures")
        other = observed.setdefault((mode, delay), (charge, wait))
        need(
            abs(charge - other[0]) < Q("0.000003") and wait == other[1], "inconsistent long stages"
        )
        if cpu == 54:
            observed[mode, delay] = charge, wait
    need(len(seen) == 90, "missing later schedule")
    return observed


def compare(rates, table):
    for (mode, extra, n), r in rates.items():
        tail_cost, tail_wait = table[mode, extra]
        total = Q(r["a_usd"]) + tail_cost
        exposure = max(Q(r["wait_pct"]), tail_wait)
        warm = max(Q(r["warm_wait_pct"]), tail_wait)
        need(
            4 <= n <= 64 and 0 <= exposure < 100 and 0 <= warm < 100,
            "outside resource or clock range",
        )
        throughput = Q(r["net_tables_s"])
        # Gross cost must leave 10% untouched after paying for all time
        # including startups. The later charge already has this adjustment.
        price_per_s = Q(74700 + 1310 * n + 222 * 48, 100000000) / Q(".90")
        minimum = 49057200 * price_per_s / (1250 - tail_cost)
        need(
            abs(49057200 * price_per_s / throughput - Q(r["a_usd"])) < Q(".00001"),
            "inconsistent rate",
        )
        yield dict(
            scenario=mode,
            learner_extra_pct=extra,
            a_cores=n,
            linear=n > 56,
            a_usd=Q(r["a_usd"]),
            later_usd=tail_cost,
            total_usd=total,
            margin=1250 - total,
            wait_pct=exposure,
            warm_wait_pct=warm,
            net_a_tables_s=throughput,
            required_a_tables_s=minimum,
            cost_wait=total <= 1250 and exposure < 5,
            cost_wait_both=total <= 1250 and max(exposure, warm) < 5,
        )


def best(rows):
    for name, pct in check_clocks.HOSTS:
        case = [r for r in rows if (r["scenario"], r["learner_extra_pct"]) == (name, pct)]
        for kind in ("cost_wait", "cost_wait_both"):
            for allow_linear in (False, True):
                candidates = [r for r in case if r[kind] and (allow_linear or not r["linear"])]
                option = min(candidates, key=lambda r: r["total_usd"], default={})
                yield dict(
                    scenario=name,
                    learner_extra_pct=pct,
                    test=kind,
                    allow_linear=allow_linear,
                    options=len(candidates),
                    a_cores=option.get("a_cores"),
                    total_usd=option.get("total_usd"),
                    wait_pct=option.get("wait_pct"),
                    warm_wait_pct=option.get("warm_wait_pct"),
                )


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(float(v), ".10g") if isinstance(v, Q) else v for k, v in row.items()}
            )


def run(guarded, screened, folder, out):
    rates = check_clocks.audit(screened, folder, folder)
    check_prices.prices(guarded, folder, balanced=True)
    table = tail(read(folder, "balanced-deeper-schedule-cost"))
    grid = list(compare(rates, table))
    out.mkdir()
    write(out, "allocation-prices", grid)
    write(out, "allocation-options", list(best(grid)))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

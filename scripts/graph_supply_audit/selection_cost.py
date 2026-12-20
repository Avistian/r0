"""Separate cost sensitivity for the synthetic shortcut-redraw experiment.

Propagate the conservative observed host factor and the cost of the new
checks through the same complete inventory. This is a feasibility study,
not a measured deployment and not permission to start any training.
"""

import argparse
import csv
import math
from pathlib import Path

from . import mask_projection, report, window_budget, worker_cost


def adjustment(r, *, trace, cpu, control, flagged):
    if (
        r["trace"] != trace
        or r["control"] != control
        or not 0 < cpu < math.inf
        or not math.isclose(r["base_cpu_s"], cpu, rel_tol=1e-8)
        or not all(0 <= r[k] < math.inf for k in ("checks_cpu_s", "redraw_cpu_s"))
        or r["retained"] != flagged
        or flagged <= 0
        or not all(r[k] >= 0 for k in ("refused", "simple", "two_level"))
        or r["new_proposals"] != r["refused"] + r["simple"] + r["two_level"] + flagged
        or any(
            r[z + "_equal"] != 650
            or r[z + "_graphs"] + r[z + "_additional"] != 9350
            or not 0 <= r[z + "_additional"] <= 3 * r[z + "_graphs"]
            for z in ("before", "after")
        )
    ):
        raise ValueError("unmatched replacement results")
    change = (r["checks_cpu_s"] + r["redraw_cpu_s"]) / cpu
    if not math.isclose(r["extra_cpu_fraction"], change, rel_tol=1e-8):
        raise ValueError("incorrect replacement time")
    return 1 + change


def capacity(supply, demand):
    if not (0 < supply < math.inf and 0 < demand < math.inf):
        raise ValueError("invalid rate")
    return dict(
        wait_floor_pct=100 * max(0, 1 - supply / demand), mean_possible=supply > 0.95 * demand
    )


def costs(controls, signal, redraw):
    def records(path, name):
        with (path / (name + ".csv")).open() as f:
            yield from csv.DictReader(f)

    cycles = {
        r["trial"]: dict(
            cpu_s=float(r["cpu_s"]),
            service_s=float(r["service_s"]),
            delivered=int(r["delivered"]),
            sha256=r["sha256"],
        )
        for r in records(controls, "cycle-controls")
    }
    a = cycles["original"]
    factor = max(mask_projection.surcharge(cycles["control"], r) for r in (a, cycles["replay"]))
    (base,) = records(signal, "signal-receipt")
    (measured,) = [
        r for r in records(signal, "signal") if r["section"] == "all" and r["population"] == "fresh"
    ]
    if (
        base["trace"] != a["sha256"]
        or base["pairs"] != measured["tables"]
        or int(base["pairs"]) != 10000
    ):
        raise ValueError("different source inputs")
    flagged = int(measured["simple"]) + int(measured["two_level"])
    (rec,) = records(redraw, "replacement-cost")
    typed = {
        k: v
        if k in ("trace", "shortcuts", "control", "events")
        else float(v)
        if k.endswith(("_s", "_fraction"))
        else int(v)
        for k, v in rec.items()
    }
    charge = adjustment(
        typed, trace=a["sha256"], cpu=a["cpu_s"], control=base["results"], flagged=flagged
    )
    return factor, charge


def price(audit, layout, controls, signal, redraw, out):
    base, extra = costs(controls, signal, redraw)
    stages, trials = window_budget.inputs(audit)
    windows = window_budget.inventory(layout)
    rows = []
    for cpus in ((48, 24, 24), (52, 24, 24), (56, 24, 24), (52, 20, 16), (56, 20, 16)):
        for scenario, scale in (
            ("masked", base),
            ("redraw", base * extra),
            ("redraw-plus-10pct", base * extra * 1.1),
        ):
            a, b, c = [
                worker_cost.resize(m, k, scale if m.stage == "A" else 1)
                for m, k in zip(stages, cpus, strict=True)
            ]
            active = a.tables / a.seconds
            for extra_time in (0, 0.1, 0.2):
                first, last, tail = [
                    window_budget.estimate(
                        m, trials[m.stage], windows[m.stage], mode="triple-A", slowdown=extra_time
                    )
                    for m in (a, b, c)
                ]
                later = last["price"] + tail["price"]
                bill = first["price"] + later
                rows.append(
                    dict(
                        measured=False,
                        scenario=scenario,
                        cores_a=a.cores,
                        cores_b=b.cores,
                        cores_c=c.cores,
                        factor=scale,
                        mean_ceiling=a.ceiling,
                        reference_tps=active,
                        **capacity(a.ceiling, active),
                        slowdown_pct=extra_time * 100,
                        a_usd=first["price"],
                        b_usd=last["price"],
                        c_usd=tail["price"],
                        total_usd=bill,
                        margin_1250=1250 - bill,
                        margin_900=900 - bill,
                        net_a_tables_s=first["net_tables_s"],
                        minimum_net_a_tables_s_1250=window_budget.net_floor(
                            a, first["tables"], 1250, later
                        ),
                    )
                )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "redraw-price", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "layout", "controls", "signal", "redraw", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    price(**vars(p.parse_args()))

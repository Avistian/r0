"""Height sensitivity only. Blend results do not qualify learner wait or quality."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from graph_supply_audit import schedule_cost, window_budget
from height_cost import check, read, write
from height_mix import RATES, SUMS, compare


def inventory(root, baseline):
    records = read(root, "length-plans")
    check([int(r["extra_bp"]) for r in records] == list(RATES), "undefined extra height fraction")
    plans = {}
    for r in records:
        bp = int(r["extra_bp"])
        raw = (root / f"extra-{bp}.jsonl").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == r["sha256"], "shape plan changed")
        rows = list(map(json.loads, raw.splitlines()))
        for new, old in zip(rows, baseline, strict=True):
            compare(new, old, bp)
        for key in SUMS:
            check(sum(w[key] for w in rows) == int(r[key]), "wrong shape total")
        plans[bp] = rows
    return plans


def prices(inputs, schedule, plans, base, trial):
    table = {}
    for r in schedule:
        k = r["scenario"], int(r["cores"]), int(float(r["slowdown_pct"]))
        check(k not in table, "duplicate budget")
        table[k] = r
    rates = schedule_cost.groups(inputs)
    check(len(table) == 90, "incomplete schedule")
    for (name, cores), rates_for_host in sorted(rates.items()):
        if name != "budget":
            continue
        model, wait = schedule_cost.early(base, rates_for_host["charged"])
        for slowdown in (0, 10, 20):
            anchor = table[name, cores, slowdown]
            check(
                math.isclose(float(anchor["a_wait_pct"]), wait, abs_tol=1e-5), "wrong input clock"
            )
            for bp, rows in plans.items():
                a = window_budget.estimate(
                    model, trial, rows, mode="triple-all", slowdown=slowdown / 100
                )
                delta = a["price"] - float(anchor["a_usd"])
                if bp == 0:
                    check(abs(delta) < 0.00001, "zero mix no longer reproduces baseline")
                yield dict(
                    cores=cores,
                    slowdown_pct=slowdown,
                    extra_bp=bp,
                    first_stage_usd=a["price"],
                    incremental_usd=delta,
                    total_usd=float(anchor["total_usd"]) + delta,
                    reduced_usd=float(anchor["reduced_usd"]) + delta,
                    input_wait="UNMEASURED" if bp else "MODELED",
                    active_s=a["work_s"],
                )


def run(archive, schedule, queues, layout, variants, out):
    base, trial = window_budget.inputs(archive)
    plans = inventory(variants, window_budget.inventory(layout)["A"])
    rows = list(
        prices(
            read(queues, "queue-rates"), read(schedule, "schedule-cost"), plans, base[0], trial["A"]
        )
    )
    check(len(rows) == 90, "missing host, clock or height choice")
    out.mkdir()
    write(out, "length-prices", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "schedule", "queues", "layout", "variants", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))

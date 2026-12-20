"""Cross-check every long-stage allocation and price joint host options.

Uses only standard Python and the retained CSVs. A worker clock and a
learner clock need not slow down together. In the fixed-wait sensitivity
the wait remains at its nominal value for all three learner timings.
"""

import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import check_clocks
import check_prices
import check_refills
from allocations import write
from check_refills import cost, need, read, same

LOW = {"B": 20, "C": 16}


def verify_long(folder, windows, stage, policy):
    phase = check_prices.TRIAL[stage]
    (trial,) = [r for r in read(folder, "variable") if r["phase"] == phase]
    (packet,) = [r for r in read(folder, "a100-packets") if r["phase"] == phase]
    weights = [
        max(Q(w[k], int(trial[k])) for k in ("tables", "groups", "cells", "flops"))
        for w in windows
        if w["stage"] == stage
    ]
    n = int(trial["workers"])
    need(n + 4 == LOW[stage] and int(trial["memory_gib"]) == 48, "wrong host")
    seconds = Q(trial["seconds"])
    cap = (Q(trial["proposal_wall_s"]) + Q(trial["extra_wall_s"])) / n
    price_floor = Q(packet["wall_s"]) - seconds
    records = {}
    need(policy in ("natural", "balanced", "packed"), "unknown policy")
    prefix = "" if policy == "natural" else policy + "-"
    anchor = read(folder, prefix + stage.lower() + "-long-depth")
    for pages in (96, 128) if policy == "packed" else (48, 64):
        for r in read(folder, f"{stage.lower()}-{policy}-{pages}-scaling"):
            cores, delay = int(r["cores"]), int(r["learner_extra_pct"])
            service = Q(r["service"])
            key = pages, cores, delay, service
            need(
                key not in records
                and r["stage"] == stage
                and int(r["pages"]) == pages
                and cores - 4 == int(r["workers"])
                and cores in range(n + 4, 65, 2)
                and delay in (0, 10, 20)
                and service in (1, Q("1.2"))
                and r["worst"] in ("initial", "heavy", "tail", "measured"),
                "duplicate or invalid resource record",
            )
            wait, start, floor = Q(r["wait_pct"]), Q(r["fill_s"]), Q(r["floor_pct"])
            need(
                0 <= floor <= wait < 100
                and wait + Q("1e-6") >= 1 + Q(".99") * floor
                and r["wait_pass"] == str(wait < 5)
                and start + Q("1e-6") >= price_floor,
                "wrong floor, startup or wait limit",
            )
            if cores == n + 4 and not delay:
                initial = [
                    x
                    for x in anchor
                    if int(x["pages"]) == pages
                    and Q(x["service_stress"]) == service
                    and 0 < Q(x["target_pct"]) < 30
                ]
                need(len(initial) == 4, "missing measured reference")
                same(
                    r["wait_pct"],
                    1 + Q(".99") * max(Q(x[k]) for x in initial for k in ("floor_pct", "wait_pct")),
                )
                same(r["fill_s"], max(price_floor, *(Q(x["startup_s"]) for x in initial)))
            period = max(seconds * 100 / (100 - wait), cap)
            for penalty in (0, 10, 20) if not delay else (delay,):
                bill = cost(weights, period * Q(100 + penalty, 100), 3, start, cores)
                if penalty == delay:
                    same(r["work_s"], bill["work_s"])
                    same(r["sessions"], bill["sessions"])
                    same(r["usd"], bill["a_usd"])
                    same(r["hours"], sum(bill[k] for k in ("setup_s", "refill_s", "work_s")) / 3600)
                for mode in ("fixed", "separate"):
                    if (mode == "fixed" and not delay) or (mode == "separate" and penalty == delay):
                        dest = mode, service, penalty, cores, pages
                        need(dest not in records, "duplicate timing")
                        records[dest] = (bill["a_usd"], wait, cores, pages, wait)
            records[key] = None
    size = 2 * len(range(n + 4, 65, 2)) * 3 * 2
    need(len(records) == 3 * size, "missing allocation")
    print(f"Verified {policy} {stage} prices for {size} long-stage host settings")
    return {k: v for k, v in records.items() if v is not None}


def combine(a, b, c, mode, scenario, delay, option):
    served = [a, b, c]
    result = dict(mode=mode, service=scenario, delay_pct=delay, choice=option)
    if any(v is None for v in served):
        return dict(result, feasible=False)
    amount = sum(v[0] for v in served)
    risk = max(v[1] for v in served)
    warm = max(v[4] for v in served)
    minimum = (
        49057200 * Q(74700 + 1310 * a[2] + 222 * 48, 100000000) / Q(".9") / (1250 - b[0] - c[0])
    )
    result.update(
        feasible=amount <= 1250 and risk < 5,
        a_cores=a[2],
        b_cores=b[2],
        c_cores=c[2],
        b_pages=b[3],
        c_pages=c[3],
        a_usd=a[0],
        b_usd=b[0],
        c_usd=c[0],
        total_usd=amount,
        margin=1250 - amount,
        a_wait=a[1],
        b_wait=b[1],
        c_wait=c[1],
        worst_wait=risk,
        warm_wait=warm,
        required_net_a_s=minimum,
    )
    return result


def compare(first, later):
    for mode in ("fixed", "separate"):
        for scenario, delay in check_clocks.HOSTS:
            service = Q("1.2") if scenario == "cpu20" else 1
            query = (mode, service, delay)
            a = first[mode, scenario, delay]
            b, c = [[v for k, v in data.items() if k[:3] == query] for data in later]
            # Preselected host and backlog. Preserve failing results.
            fixed = [
                next(v for v in vs if v[2:4] == key)
                for vs, key in zip((a, b, c), ((54, 96), (20, 48), (16, 48)), strict=True)
            ]
            yield combine(*fixed, mode, scenario, delay, "reference")
            for label, field in (("paced", 1), ("both", 4)):
                chosen = [
                    min((v for v in pool if v[field] < 5), default=None) for pool in (a, b, c)
                ]
                yield combine(*chosen, mode, scenario, delay, label)


def inputs(guarded, screened, folder):
    raw = guarded.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == check_prices.PLAN, "wrong long-stage layout")
    windows = list(map(json.loads, raw.splitlines()))
    check_refills.audit(screened, folder, folder)
    first = {}
    separate = list(check_clocks.audit(screened, folder, folder).values())
    for mode, rows in (("fixed", read(folder, "refill-prices")), ("separate", separate)):
        for r in rows:
            if int(r.get("depth", 12)) != 12 or r["scenario"] not in ("budget", "cpu20"):
                continue
            penalty = int(Q(r.get("slowdown_pct", r.get("learner_extra_pct"))))
            key = mode, r["scenario"], penalty
            first.setdefault(key, []).append(
                (Q(r["a_usd"]), Q(r["wait_pct"]), int(r["cores"]), 96, Q(r["warm_wait_pct"]))
            )
    return windows, first


def run(guarded, screened, folder, out):
    windows, first = inputs(guarded, screened, folder)
    out.mkdir()
    for policy in ("natural", "balanced"):
        later = [verify_long(folder, windows, s, policy) for s in "BC"]
        rows = list(compare(first, later))
        need(len(rows) == 36, "incomplete host selection")
        write(out, f"{policy}-combined-hosts", rows)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

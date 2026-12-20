"""Join the three input simulations without using a short queue as a steady rate.

The results concern input and cost feasibility at historical learner speeds.
They never claim a measured end-to-end MFU, approval, or a provider bill.
"""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from graph_supply import demand

from . import contexts, later_wait, queue_price, report, window_budget, worker_cost


def recalibrate(base, seconds, startup):
    """Keep the original start charge and the observed elapsed-time floor."""
    if not (0 < seconds < math.inf and 0 <= startup < math.inf):
        raise ValueError("invalid setup or work duration")
    work = max(seconds, base.seconds)
    gap = max(startup, base.packet_s - base.seconds)
    return replace(base, seconds=work, packet_s=work + gap)


def early(base, row):
    """Include steady-state CPU limits when finite prefill covers a deficit."""
    resized = worker_cost.resize(base, int(row["cores"]), 1)
    ceiling = float(row["ceiling"])
    if base.stage != "A" or not 0 < ceiling <= resized.ceiling * (1 + 1e-8):
        raise ValueError("invalid Stage A capacity")
    active = float(row["active_s"])
    elapsed = float(row["elapsed_s"])
    queue_price.wait(active, elapsed, 0)
    # The corrected timing traces cover three fixed 40,000-table windows.
    duration = max(elapsed, 120000 / ceiling)
    loss = queue_price.wait(active, duration, 1)
    seconds = duration * base.tables / (120000 * 0.99)
    return recalibrate(replace(resized, ceiling=ceiling), seconds, float(row["startup_s"])), loss


def later(base, rows, target, stress):
    """Charge the slowest delivery fraction and largest prefill separately."""
    if base.stage not in ("B", "C") or stress not in (1, 1.2) or not 0 < target < 30:
        raise ValueError("invalid long-stage reference")
    subset = [
        r
        for r in rows
        if r["target_pct"]
        and math.isclose(float(r["target_pct"]), target, rel_tol=1e-8)
        and float(r["service_stress"]) == stress
    ]
    if (
        len(subset) != 4
        or {r["workload"] for r in subset} != {"measured", "initial", "heavy", "tail"}
        or any(r["stage"] != base.stage or int(r["workers"]) != base.workers for r in subset)
    ):
        raise ValueError("unmatched later trials")
    loss = max(later_wait.bound(float(r["wait_pct"]), float(r["floor_pct"])) for r in subset)
    setup = [float(r["startup_s"]) for r in subset]
    if not all(0 <= n < math.inf for n in setup) or loss >= 100:
        raise ValueError("unbounded long-stage wait")
    # Retain the original packet duration, including its small exposed wait.
    return recalibrate(base, base.seconds / (1 - loss / 100), max(setup)), loss


def possible(usd, losses):
    if not 0 < usd < math.inf or len(losses) != 3 or not all(0 <= wait <= 100 for wait in losses):
        raise ValueError("invalid cost or stage gates")
    return usd <= 1250 and max(losses) < 5


def groups(rows):
    by = {}
    for r in rows:
        key = r["scenario"], int(r["cores"])
        rates = by.setdefault(key, {})
        if r["rate"] in rates:
            raise ValueError("duplicate rate")
        rates[r["rate"]] = r
    inventory = {
        (label, cores)
        for label in ("trace", "pilot", "budget", "cpu10", "cpu20")
        for cores in (44, 48, 50, 52, 54, 56)
    }
    if set(by) != inventory or any(set(pair) != {"charged", "warm"} for pair in by.values()):
        raise ValueError("incomplete rate grid")
    return by


def price(key, base, charged, warm, tail, trials, windows):
    """Include both measured and smaller B/C hosts. Never credit faster warm demand."""
    counts = [sum(w["tables"] for w in windows[s]) for s in "ABC"]
    if (
        counts != [49_057_200, 822_400, 120_400]
        or [m.stage for m, _ in tail] != ["B", "C"]
        or not int(charged["cores"]) == int(warm["cores"]) == key["cores"]
    ):
        raise ValueError("wrong three-stage inventory")
    a, wait = early(base, charged)
    _, faster = early(base, warm)
    (b, loss_b), (c, loss_c) = tail
    losses = [wait, loss_b, loss_c]
    for extra in (0, 0.1, 0.2):

        def quote(m, delay=extra):
            return window_budget.estimate(
                m, trials[m.stage], windows[m.stage], mode="triple-all", slowdown=delay
            )

        first = quote(a)
        totals = [first, quote(b), quote(c)]
        subtotal = totals[1]["price"] + totals[2]["price"]
        total = first["price"] + subtotal
        reduced = first["price"] + sum(
            quote(worker_cost.resize(m, m.workers + 4, 1))["price"] for m in (b, c)
        )
        yield dict(
            **key,
            slowdown_pct=extra * 100,
            a_usd=first["price"],
            b_usd=totals[1]["price"],
            c_usd=totals[2]["price"],
            total_usd=total,
            reduced_usd=reduced,
            margin=1250 - total,
            hours=sum(row["paid_hours"] for row in totals),
            a_wait_pct=wait,
            warm_wait_pct=faster,
            b_wait_pct=loss_b,
            c_wait_pct=loss_c,
            net_a_tables_s=first["net_tables_s"],
            minimum_a_tables_s=window_budget.net_floor(a, counts[0], 1250, subtotal),
            within_cost_and_wait=possible(total, losses),
            warm_within_cost_and_wait=possible(total, [faster, loss_b, loss_c]),
            reduced_within_cost_and_wait=possible(reduced, losses),
        )


def check_source(m, inputs, original, packet, *, balanced=False):
    policy = later_wait.pool.BalancedTall.balance_version if balanced else "natural"
    if (
        [r["workload"] for r in inputs] != ["measured", "initial", "heavy", "tail"]
        or [r.get("balance", "natural") for r in inputs] != ["natural", policy, policy, policy]
        or len({r["sha256"] for r in inputs}) != 4
        or inputs[0]["sha256"] != packet["measurements_sha256"]
        or original["workload"] != "original"
        or original["stage"] != m.stage
        or int(original["workers"]) != m.workers
        or int(original["tables"]) != m.tables
        or not 0 <= float(original["actual_wait_pct"]) < 100
        or original["target_pct"]
    ):
        raise ValueError("unmatched clock source")


def buffered(base, clocks, depths, pages):
    """Match the same accepted work and producer demand at a different page count."""
    if type(pages) is not int or pages not in (24, 32, 48):
        raise ValueError("unpriced long-stage buffer")
    capacity = later_wait.pool.configuration(base.phase).page_bytes * pages / (1 << 30)
    key = ("stage", "workload", "workers", "target_pct", "service_stress")
    invariant = (
        "groups",
        "tables",
        "service_s",
        "service_multiplier",
        "worker_capacity",
        "learner_s",
        "demand",
        "floor_pct",
    )
    paired = {
        tuple(r[k] for k in key): r
        for r in clocks
        if r["target_pct"] and 0 < float(r["target_pct"]) < 30
    }
    selected = [r for r in depths if int(r["pages"]) == pages]
    if len(paired) != 8 or len(selected) != 8:
        raise ValueError("incomplete long-stage buffer replay")
    for row in selected:
        source = paired.pop(tuple(row[k] for k in key), None)
        if (
            source is None
            or row["actual_wait_pct"]
            or row["stage"] != base.stage
            or int(row["workers"]) != base.workers
            or float(row["buffer_gib"]) != capacity
            or any(row[k] != source[k] for k in invariant)
        ):
            raise ValueError("unmatched buffer workload or hardware")
        busy, elapsed = float(row["learner_s"]), float(row["elapsed_s"])
        if not (
            0 < busy <= elapsed < math.inf
            and math.isclose(
                queue_price.wait(busy, elapsed, 0), float(row["wait_pct"]), abs_tol=2e-6
            )
        ):
            raise ValueError("inconsistent buffer clock")
    return selected


def study(audit, layout, early_cost, mid, end, out, *, pages=16, balanced=False):
    if type(pages) is not int or pages not in (16, 24, 32, 48):
        raise ValueError("unpriced long-stage buffer")
    stages, trials = window_budget.inputs(audit)
    windows = window_budget.inventory(layout)
    packets = {}
    evidence = []

    def read(label, where, name):
        path = where / (name + ".csv")
        evidence.append(dict(stage=label, file=path.name, sha256=contexts.digest(path)))
        with path.open() as f:
            return list(csv.DictReader(f))

    for row in read("all", audit, "a100-packets"):
        packets[row["phase"]] = row
    (sample,) = read("A", early_cost, "queue-inputs")
    if (
        sample["plan"] != window_budget.PLAN
        or sample["measured"] != "False"
        or int(sample["trace_graphs"]) + int(sample["trace_reused"]) != 112200
        or int(sample["trace_equal"]) != 7800
    ):
        raise ValueError("wrong screened source")
    rates = groups(read("A", early_cost, "queue-rates"))
    tail = {1: [], 1.2: []}
    phases = []
    for m, folder in zip(stages[1:], (mid, end), strict=True):
        inputs = read(m.stage, folder, "long-inputs")
        timings = read(m.stage, folder, "long-wait")
        if len(timings) != 25:
            raise ValueError("missing long-stage replay")
        check_source(m, inputs, timings[0], packets[m.phase], balanced=balanced)
        if pages != 16:
            timings = buffered(m, timings, read(m.stage, folder, "long-depth"), pages)
        mfu = 100 * m.tables * m.gflops * 1e9 / (demand.PEAK * m.seconds)
        for stress in tail:
            adjusted, loss = later(m, timings, mfu, stress)
            tail[stress].append((adjusted, loss))
            phases.append(
                dict(
                    stage=m.stage,
                    pages=pages,
                    balanced=balanced,
                    mfu_pct=mfu,
                    stress=stress,
                    original_s=m.seconds,
                    charged_s=adjusted.seconds,
                    fill_s=adjusted.packet_s - adjusted.seconds,
                    wait_pct=loss,
                )
            )
    rows = []
    for (name, cores), pair in rates.items():
        # B and C have two measured-service sensitivities. In both of the
        # extra CPU stresses use the slower one. Do not interpolate a run.
        stress = 1.2 if name in ("cpu10", "cpu20") else 1
        key = dict(scenario=name, cores=cores, long_pages=pages, balanced=balanced)
        rows.extend(
            price(key, stages[0], pair["charged"], pair["warm"], tail[stress], trials, windows)
        )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "schedule-cost", rows)
    report._write(out, "schedule-later", phases)
    report._write(out, "schedule-sources", evidence)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "layout", "early-cost", "mid", "end", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--pages", type=int, choices=(16, 24, 32, 48), default=16)
    p.add_argument("--balanced", action="store_true")
    study(**vars(p.parse_args()))

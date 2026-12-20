"""Audit CPU service and resource sensitivity. No submission or spend authority.

Use the actual linked clock at its measured hardware limits first. Downsize
only as an explicit counterfactual, with unchanged memory, no speedup credit,
all rejected work retained and separate jitter tests in queue_model.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from graph_supply import demand

from . import envelope, exposure, report


def role(r):
    return r.get("balance", "other-typed") if r["group"] == "typed" else r["group"]


def census(events):
    totals = defaultdict(Counter)
    for r in events:
        if r["section"] not in ("attempt", "extra-attempt"):
            continue
        service = r["wall"]
        why = r.get("reason", "")
        if not (
            0 <= service < math.inf
            and 0 <= r["cpu"] < math.inf
            and (r["status"] == "accepted" or (r["status"] == "refused" and why))
        ):
            raise ValueError("unaccounted worker outcome")
        extra = r["section"] == "extra-attempt"
        refused = r["status"] == "refused"
        delivered = not (extra or refused)
        group = role(r)
        row = dict(
            proposals=1,
            delivered=int(delivered),
            refused=int(refused),
            surplus=int(extra and not refused),
            service_s=service,
            cpu_s=r["cpu"],
            used_s=delivered * service,
            undelivered_s=(not delivered) * service,
            refused_s=refused * service,
            surplus_s=(extra and not refused) * service,
            imbalance_s=why.startswith("minority outside") * service,
            constant_s=(why == "constant_target") * service,
            unpredictable_s=(why == "unpredictable") * service,
            filter_s=r.get("filter_s", 0) + r.get("base_filter_s", 0),
            pack_s=r.get("pack_s", 0),
        )
        totals[group].update(row)
        totals["all"].update(row)
    return totals


def bound(total, *, workers, target):
    """At the break-even boundary exactly five percent wait already fails."""
    tables, work, used = total["delivered"], total["service_s"], total["used_s"]
    free = work - total["refused_s"]
    allowed = workers * tables / (0.95 * target)
    return dict(
        workers=workers,
        target_tables_s=target,
        allowed_service_s=allowed,
        observed_service_s=work,
        minimum_speedup=work / allowed,
        ideal_wait_pct=100 * max(0, 1 - workers * tables / (target * work)),
        passes_capacity=work < allowed,
        zero_refusal_wait_pct=100 * max(0, 1 - workers * tables / (target * free)),
        zero_refusal_possible=free < allowed,
        used_only_wait_pct=100 * max(0, 1 - workers * tables / (target * used)),
        remove_refused_pct=100 * max(0, work - allowed) / total["refused_s"]
        if total["refused_s"]
        else None,
    )


def resize(m, cores, factor):
    if (
        type(cores) is not int
        or not 1 <= factor < math.inf
        or not 3 < cores <= m.cores
        or m.stage != "A"
        and cores < m.workers + 4
    ):
        raise ValueError("unsupported resource projection")
    workers = cores - 3 if m.stage == "A" else m.workers
    if workers > m.workers:
        raise ValueError("unsupported producer count")
    return replace(
        m, workers=workers, cores=cores, ceiling=m.ceiling * workers / m.workers / factor
    )


def sensitivity(trials, counts):
    for cores in ((56, 24, 24), (48, 24, 24), (44, 24, 24), (44, 20, 16)):
        for surcharge in (1, 1.2):
            for mode in ("steady", "refill", "triple-A"):
                for slowdown in (0, 0.10, 0.20):
                    stages = []
                    wait = 0
                    for trial, n, r in zip(trials, cores, counts, strict=True):
                        # The surcharge affects the A generator only. The workload margin
                        # applies to all stages after imposing the service floor.
                        m = resize(trial, n, surcharge if trial.stage == "A" else 1)
                        tables = int(r["tables"])
                        gflops = (
                            max(
                                int(r["flops"]) / tables,
                                exposure.expected(r["recipe"], exposure.CAPS[m.stage]),
                            )
                            / 1e9
                        )
                        stages.append(
                            envelope.price(
                                m,
                                tables,
                                gflops,
                                mode=mode,
                                slowdown=slowdown,
                                span=40000 if trial.stage == "A" else trial.tables,
                            )
                        )
                        wait = max(wait, 100 * max(0, 1 - m.ceiling * m.seconds / m.tables))
                    total = sum(entry["price"] for entry in stages)
                    yield dict(
                        allocation="-".join(map(str, cores)),
                        mode=mode,
                        a_worker_multiplier=surcharge,
                        slowdown_pct=100 * slowdown,
                        rate_floor_wait_pct=wait,
                        hours=sum(entry["hours"] for entry in stages),
                        total_usd=total,
                        margin_900=900 - total,
                        margin_1250=1250 - total,
                    )


def build(audit, trace, schedule, out):
    with (audit / "a100-packets.csv").open() as stream:
        (packet,) = [r for r in csv.DictReader(stream) if r["phase"] == "linked"]
    with trace.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != packet["measurements_sha256"]:
            raise ValueError("unexpected linked trace")
        stream.seek(0)
        costs = census(map(json.loads, stream))
    totals = costs["all"]
    linked = envelope.linked_measurement(audit)
    if totals["delivered"] != linked.tables or not math.isclose(
        totals["service_s"], linked.tables * linked.workers / linked.ceiling, rel_tol=1e-8
    ):
        raise ValueError("unmatched worker bill")
    trials = [linked, *(t for t in envelope.load(audit) if t.stage != "A")]
    with schedule.open() as stream:
        counts = list(csv.DictReader(stream))
    if [(r["stage"], r["recipe"], int(r["tables"])) for r in counts] != [
        ("A", "C128", 49057200),
        ("B", "C", 822400),
        ("C", "C", 120400),
    ] or [m.stage for m in trials] != list("ABC"):
        raise ValueError("this calculation only covers the original linked recipe")
    target = counts[0]
    unit = int(target["flops"]) / int(target["tables"])
    limits = []
    for workers in (53, 61):
        for mfu in (30, 50):
            row = bound(totals, workers=workers, target=demand.PEAK * mfu / 100 / unit)
            limits.append(dict(target_mfu_pct=mfu, **row))
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "worker-cost", [dict(group=k, **v) for k, v in sorted(costs.items())])
    report._write(out, "worker-break-even", limits)
    report._write(out, "resource-options", list(sensitivity(trials, counts)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "trace", "schedule", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    build(a.audit, a.trace, a.schedule, a.out)

"""Reconcile each variable group with its table addresses and actual training clock."""

import math
from collections import Counter, defaultdict
from dataclasses import asdict

from graph_supply import demand, strata, variable, variable_pool

from . import delivery
from .clocks import check, close, verify_wait


def inventory(case, groups, attempts):
    index = defaultdict(list)
    accepted = {}
    origins = set()
    all_ids = set()
    for r in attempts:
        check(0 <= r["worker"] < case.workers and r["address"] not in all_ids, "worker or address")
        all_ids.add(r["address"])
        check(r["cpu"] >= 0 and r["wall"] >= 0, "proposal duration")
        index[r["slot"]].append(r)
    check(set(index) == set(range(case.count)), "inventory")
    for gid, g in enumerate(groups):
        for bundle in variable.bundles(g):
            previous = None
            for slot in bundle.slots:
                roles = strata.role(slot)
                rows = index[slot]
                for i, r in enumerate(rows):
                    proposal = variable.issue(slot, g.rows, case.count, case.offset, i, previous)
                    check(
                        r["gid"] == gid and r["attempt"] == i and r["width"] == g.width,
                        "proposal sequence",
                    )
                    check(
                        all(r.get(k) == v for k, v in asdict(proposal).items()), "proposal identity"
                    )
                    check((r["family"] == "graph_scm") == (roles[0] != "equal"), "source")
                    if hasattr(proposal, "origin"):
                        check(previous is not None, "missing parent")
                        check(r["worker"] == previous["worker"] and 1 <= r["part"] <= 3, "sibling")
                    else:
                        check("origin" not in r and "part" not in r, "unexpected continuation")
                    if i == len(rows) - 1:
                        context = demand.context_size(g.rows)
                        check(
                            r["status"] == r["oob"] == "accepted" and r["fit_rows"] == context,
                            "admission",
                        )
                        check(
                            0 < r["active"] <= g.width and 0 <= r["pvalue"] <= 1,
                            "active columns or OOB",
                        )
                        if roles[2]:
                            lo, hi = strata.bounds(context)
                            check(
                                r["min_class"] >= lo
                                and (r["min_class"] <= hi) == (roles[2] == "rare")
                                and r["selected"] == roles[2],
                                "balance",
                            )
                        accepted[slot] = r
                        origins.add(r.get("origin", r["address"]))
                        previous = r
                    else:
                        check(r["status"] == "refused" and r["reason"], "hidden refusal")
                        previous = None
    check(
        Counter((r["group"], r["classes"], r.get("balance")) for r in accepted.values())
        == strata.quotas(case.count),
        "role counts",
    )
    actual = Counter(r.get("origin", r["address"]) for r in accepted.values())
    check(max(actual.values()) <= 4, "draw count")
    equal = sum(r["group"] == "equal" for r in accepted.values())
    return accepted, dict(
        equal=equal,
        distinct_graphs=len(origins) - equal,
        reused=case.count - len(origins),
        max_uses=max(actual.values()),
    )


def results(phase, events):
    case = variable_pool.configuration(phase)
    header = delivery._one(events, "case")
    check(
        all(header[k] == v for k, v in asdict(case).items())
        and header["schedule"] == variable.VERSION
        and header["graph_version"] == "graph-scm-fp32-4096-v7",
        "variable conditions",
    )
    groups = case.series()
    updates = events["update"]
    cold = delivery._one(events, "cold")
    stats = delivery._one(events, "live")
    check(
        stats["status"] == "complete"
        and len(groups) == len(updates) == cold["groups"]
        and not events["failure"],
        "completed groups",
    )
    check(stats["outcomes"] == Counter(r["status"] for r in events["attempt"]), "proposal counts")
    check(stats["tables"] == case.count and close(stats["cold_s"], cold["seconds"]), "cold fill")
    accepted, inventory_counts = inventory(case, groups, events["attempt"])
    verify_wait(cold["start"], updates, stats)
    flops = 0
    cells = 0
    pending = Counter()
    steps = Counter()
    for gid, (r, g) in enumerate(zip(updates, groups, strict=True)):
        check(
            r["gid"] == gid
            and (r["rows"], r["width"], r["count"]) == (g.rows, g.width, len(g.slots)),
            "order and shape",
        )
        check(r["addresses"] == [accepted[s]["address"] for s in g.slots], "wrong input")
        cls = bool(accepted[g.slots[0]]["classes"])
        check(r["classification"] is cls and 0 <= r["loss"] < math.inf, "loss head")
        key = None if case.shared else cls
        pending[key] += len(g.slots)
        check(r["window"] == pending[key], "gradient weight")
        if r["stepped"]:
            check(0 <= r["grad_norm"] < math.inf, "grad norm")
            steps[key] += 1
            pending[key] = 0
        else:
            check(r["grad_norm"] is None and pending[key] < 128, "gradient window")
        check(r["optimizer_step"] == steps[key] + (2 if case.shared else 1), "optimizer counter")
        flops += (
            3
            * len(g.slots)
            * demand.forward_flops(g.rows, g.width, demand.context_size(g.rows), cls, pooled=True)
        )
        cells += len(g.slots) * g.rows * g.width
    check(
        not any(pending.values()) and sum(steps.values()) == stats["steps"], "unapplied gradients"
    )
    elapsed = stats["seconds"]
    check(
        stats["flops"] == flops
        and close(stats["mfu"], flops / (312e12 * elapsed))
        and close(stats["tables_per_second"], case.count / elapsed),
        "MFU",
    )
    check(stats["peak_gib"] == max(r["peak_gib"] for r in updates), "peak")
    return dict(
        phase=phase,
        cores=case.workers + 2,
        tables=case.count,
        **inventory_counts,
        refused=stats["outcomes"]["refused"],
        groups=len(groups),
        steps=stats["steps"],
        cells=cells,
        flops=flops,
        cold_s=cold["seconds"],
        seconds=elapsed,
        tables_s=case.count / elapsed,
        compute_s=elapsed - stats["wait_s"],
        wait_pct=100 * stats["wait_fraction"],
        mfu_pct=100 * stats["mfu"],
        peak_gib=stats["peak_gib"],
        wall_s=stats["wall_s"],
        peak_worker_kib=stats["peak_worker_kib"],
    )

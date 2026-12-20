"""Reconcile each variable group with its table addresses and actual training clock."""

import math
from collections import Counter, defaultdict
from dataclasses import asdict

from graph_supply import (
    campaign,
    demand,
    gpu_budget,
    input_replay,
    relay,
    strata,
    variable,
    variable_pool,
)

from . import delivery
from .clocks import check, close, device_span, verify_wait

SCREEN_VERSION = "support-screen-367-v1"


def screen_outcome(r):
    if r.get("quality_version") != SCREEN_VERSION:
        raise ValueError("unknown screen")
    raw = r["raw_status"]
    stage = r["screen"]
    k = r["classes"]
    reason = r.get("reason")
    if r["status"] == "accepted" and reason is not None:
        raise ValueError("screen admission carries a refusal")
    if raw == "refused":
        if (
            stage != "not_scored"
            or r["status"] != "refused"
            or not isinstance(reason, str)
            or not reason.strip()
            or reason.startswith("screen_")
            or any(field in r for field in ("shortcut_s", "confirmation", "shuffled"))
        ):
            raise ValueError("changed original refusal")
        return "raw"
    if raw != "accepted" or r["oob"] != "accepted":
        raise ValueError("unaccounted raw proposal")
    if k not in (0, 2):
        if r["status"] != "accepted" or stage != "not_scored":
            raise ValueError("changed multiclass selection")
        return "retained"
    if not 0 <= r["shortcut_s"] < float("inf"):
        raise ValueError("invalid selection time")
    if stage == "retained" and r["status"] == "accepted":
        return stage
    if (
        stage != ("simple" if k else "two_level")
        or r["status"] != "refused"
        or r.get("reason") != "screen_" + stage
    ):
        raise ValueError("unexpected selection change")
    return stage


def inventory(case, groups, attempts, *, overflow=None):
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
        for bundle in case.bundles(g):
            previous = None
            for slot in bundle.slots:
                roles = case.role(slot)
                rows = index[slot]
                for i, r in enumerate(rows):
                    proposal = variable.issue(
                        slot,
                        g.rows,
                        case.count,
                        case.offset,
                        i,
                        previous,
                        role=case.role,
                        overflow=overflow,
                    )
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
                            r["status"] == r["oob"] == "accepted"
                            and r["fit_rows"] == min(context, 4096),
                            "admission",
                        )
                        check(
                            0 < r["active"] <= g.width and 0 <= r["pvalue"] <= 1,
                            "active columns or OOB",
                        )
                        if roles[2]:
                            lo, hi = strata.bounds(r["fit_rows"])
                            check(
                                type(r["min_class"]) is int
                                and lo <= r["min_class"] <= r["fit_rows"] // 2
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
        == Counter(case.role(i) for i in range(case.count)),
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


def extras(case, accepted, proposals, counts, *, overflow=None):
    """Extra proposals consume CPU but cannot count as delivered or as required trials."""
    from graph_supply import speculative

    check(Counter(r["status"] for r in proposals) == counts, "speculative costs")
    prior = Counter()
    cpu = 0.0
    for r in proposals:
        slot = r["slot"]
        best = accepted[slot]
        n, f = best["rows"], best["width"]
        prior[slot] += 1
        attempt = best["attempt"] + prior[slot]
        proposal = variable.issue(
            slot, n, case.count, case.offset, attempt, None, overflow=overflow
        )
        check(
            isinstance(case, variable_pool.Rolling)
            and speculative.difficult(variable.Group(n, f, (slot,)))
            and all(r.get(k) == v for k, v in asdict(proposal).items())
            and r["attempt"] == attempt
            and r["gid"] == best["gid"]
            and r["width"] == f
            and 0 <= r["worker"] < case.workers
            and 0 <= r["cpu"] < math.inf
            and 0 <= r["wall"] < math.inf,
            "speculative proposal",
        )
        check(
            (r["status"] == "refused" and r["reason"])
            or (
                r["status"] == "accepted"
                and r["oob"] == "accepted"
                and r["fit_rows"] == demand.context_size(n)
            ),
            "speculative admission",
        )
        cpu += r["cpu"]
    return dict(
        extra_accepted=counts.get("accepted", 0),
        extra_refused=counts.get("refused", 0),
        extra_cpu_s=cpu,
    )


def buffer(case, groups, events, stats):
    from . import sweep

    sweep.verify_dispatch(events)
    ready_peak = 0
    open_peak = 0
    check(len(events["buffer"]) == len(groups), "missing buffer records")

    active = {i: i for i in range(min(case.pages, len(groups)))}
    rolling = isinstance(case, variable_pool.Rolling)
    for position, (row, r) in enumerate(zip(events["buffer"], events["update"], strict=True)):
        gid = row["gid"]
        ready = row["ready"]
        check(
            gid in active
            and r["gid"] == gid
            and row["open_groups"] == sorted(active)
            and row["page"] == active[gid]
            and gid in ready
            and set(ready) <= set(active)
            and len(set(ready)) == len(ready)
            and gid == (min(ready) if rolling else position),
            "unavailable group or staging page",
        )
        ready_tables = sum(len(groups[i].slots) for i in ready)
        if rolling and position == 0:
            initial = sum(len(groups[i].slots) for i in active)
            first = delivery._one(events, "cold")
            check(
                first["ready_tables"] == ready_tables
                and first["ready"] == len(ready)
                and ready_tables >= min(case.prefill, max(1, initial // 3)),
                "prefill",
            )
        ready_peak = max(ready_peak, ready_tables)
        open_peak = max(open_peak, sum(len(groups[i].slots) for i in active))
        page = active.pop(gid)
        if position + case.pages < len(groups):
            active[position + case.pages] = page
        check(
            r["pinned"] is True and r["full_copy_s"] >= 0 and r["slots"] == list(groups[gid].slots),
            "unpinned or incorrect page",
        )
    check(
        ready_peak == stats["peak_ready_tables"]
        and open_peak == stats["peak_in_flight"]
        and close(sum(r["full_copy_s"] for r in events["update"]), stats["full_copy_s"]),
        "staging buffer totals",
    )


def efficiency(header, stats, per_table, per_batch):
    """Preserve the raw historical counter and compare at equal batch accounting."""
    version = header.get("counter")
    raw = per_table if version is None else per_batch
    denom = demand.PEAK * stats["seconds"]
    check(
        version in (None, demand.BATCH_COUNTER)
        and stats["flops"] == raw
        and close(stats["mfu"], raw / denom),
        "MFU",
    )
    return dict(
        reported_flops=raw,
        reported_mfu_pct=100 * stats["mfu"],
        flops=per_batch,
        mfu_pct=100 * (per_batch / denom),
    )


def training(series, updates, count):
    """Flush each head per window. Optimizer steps accumulate across boundaries."""
    case = series.cases[0]
    groups = series.groups
    flops = scheduled = 0
    cells = 0
    pending = Counter()
    steps = Counter()
    left = Counter(
        (series.index(i), None if case.shared else bool(case.role(g.slots[0])[1]))
        for i, g in enumerate(groups)
    )
    check(sorted(r["gid"] for r in updates) == list(range(len(groups))), "group coverage")
    for position, r in enumerate(updates):
        gid = r["gid"]
        index = series.index(position)
        check(series.index(gid) == index, "window boundary")
        g = groups[gid]
        check(
            (isinstance(case, variable_pool.Rolling) or gid == position)
            and (r["rows"], r["width"], r["count"]) == (g.rows, g.width, len(g.slots)),
            "order and shape",
        )
        cls = bool(case.role(g.slots[0])[1])
        check(r["classification"] is cls and 0 <= r["loss"] < math.inf, "loss head")
        key = None if case.shared else cls
        pending[key] += len(g.slots)
        check(r["window"] == pending[key], "gradient weight")
        left[index, key] -= 1
        check(
            r["stepped"] is (pending[key] >= 128 or not left[index, key]),
            "incorrect window boundary",
        )
        if r["stepped"]:
            check(0 <= r["grad_norm"] < math.inf, "grad norm")
            steps[key] += 1
            pending[key] = 0
        else:
            check(r["grad_norm"] is None and pending[key] < 128, "gradient window")
        check(
            r["optimizer_step"] == steps[key] + (2 if case.shared or case.calibrated else 1),
            "optimizer counter",
        )
        flops += (
            3
            * len(g.slots)
            * demand.forward_flops(g.rows, g.width, demand.context_size(g.rows), cls, pooled=True)
        )
        schedule = case.schedule(g).balanced().options()["schedule"]
        scheduled += 3 * demand.batch_forward_flops(
            g.rows, g.width, demand.context_size(g.rows), cls, len(g.slots), schedule
        )
        cells += len(g.slots) * g.rows * g.width
    check(not any(pending.values()) and sum(steps.values()) == count, "unapplied gradients")
    return dict(cells=cells, flops=flops, scheduled=scheduled)


def results(phase, events):
    case = variable_pool.configuration(phase)
    header = delivery._one(events, "case")
    check(
        all(header[k] == v for k, v in asdict(case).items())
        and header["schedule"] == variable.VERSION
        and header["graph_version"] == "graph-scm-fp32-4096-v7",
        "variable conditions",
    )
    if isinstance(case, variable_pool.Extended) or "equal_version" in header:
        check(header.get("equal_version") == "equal-weight-512-fp32-v6", "Equal-weight version")
    series = relay.Series((case,))
    groups = series.groups
    updates = events["update"]
    if isinstance(case, variable_pool.Buffered) or "input_version" in header:
        check(header.get("input_version") == input_replay.VERSION, "input identity version")
        input_replay.Schedule(case, updates)
    cold = delivery._one(events, "cold")
    stats = delivery._one(events, "live")
    check(
        stats["status"] == "complete"
        and len(groups) == len(updates) == cold["groups"]
        and not events["failure"]
        and not events["pending-attempt"],
        "completed groups",
    )
    check(stats["outcomes"] == Counter(r["status"] for r in events["attempt"]), "proposal counts")
    check(stats["tables"] == case.count and close(stats["cold_s"], cold["seconds"]), "cold fill")
    overflow = campaign.verify(
        case, events["grant"], [*events["attempt"], *events["extra-attempt"]]
    )
    accepted, inventory_counts = inventory(case, groups, events["attempt"], overflow=overflow)
    extra = extras(
        case, accepted, events["extra-attempt"], stats.get("extra", {}), overflow=overflow
    )
    verify_wait(cold["start"], updates, stats)
    if case.calibrated:
        buffer(case, groups, events, stats)
    work = training(series, updates, stats["steps"])
    for row in updates:
        check(
            row["addresses"] == [accepted[s]["address"] for s in groups[row["gid"]].slots],
            "wrong input",
        )
    elapsed = stats["seconds"]
    check(
        close(stats["tables_per_second"], case.count / elapsed),
        "tables per second",
    )
    check(stats["peak_gib"] == max(r["peak_gib"] for r in updates), "peak")
    return dict(
        phase=phase,
        stage=case.stage,
        routing_version=header.get("routing_version", "legacy"),
        workers=case.workers,
        cores=gpu_budget.resources(phase)["cpu"][1],
        memory_gib=gpu_budget.resources(phase)["memory"][1] // 1024,
        peak_in_flight=stats["peak_in_flight"],
        peak_ready_tables=stats["peak_ready_tables"],
        full_copy_s=stats["full_copy_s"],
        tables=case.count,
        **inventory_counts,
        **extra,
        extra_wall_s=sum(r["wall"] for r in events["extra-attempt"]),
        recipe=case.recipe,
        seed=case.seed,
        offset=case.offset,
        grant_pages=len(events["grant"]),
        cold_tables=(
            sum(len(groups[i].slots) for i in events["buffer"][0]["ready"])
            if case.calibrated
            else None
        ),
        cpu_s=sum(r["cpu"] for r in events["attempt"]),
        proposal_wall_s=sum(r["wall"] for r in events["attempt"]),
        refused=stats["outcomes"]["refused"],
        groups=len(groups),
        steps=stats["steps"],
        cells=work["cells"],
        **efficiency(header, stats, work["flops"], work["scheduled"]),
        cold_s=cold["seconds"],
        seconds=elapsed,
        tables_s=case.count / elapsed,
        compute_s=elapsed - stats["wait_s"],
        **device_span(updates, elapsed, required=header.get("recorded_spans", False)),
        wait_pct=100 * stats["wait_fraction"],
        peak_gib=stats["peak_gib"],
        wall_s=stats["wall_s"],
        peak_worker_kib=stats["peak_worker_kib"],
    )

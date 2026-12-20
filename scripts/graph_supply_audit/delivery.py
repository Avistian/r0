"""Independently reconcile a supply trial with the scheduled addresses and demand."""

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import fields

from graph_supply.delivery import Case, cases
from graph_supply.demand import context_size, tables_per_second
from graph_supply.plan import Plan


def _check(condition, reason):
    if not condition:
        raise ValueError(f"invalid supply receipt: {reason}")


def _one(sections, name):
    _check(len(sections[name]) == 1, name)
    return sections[name][0]


def require_schedule(case, request):
    from graph_supply import reuse, strata

    if case.offset in (55_100_000, 65_100_000):
        _check(request.get("graph_version") == "graph-scm-fp32-4096-v6", "graph version")
    if case.offset in (56_100_000, 57_100_000, 66_100_000, 67_100_000, 68_100_000):
        _check(request.get("graph_version") == "graph-scm-fp32-4096-v7", "graph version")
    if case.repeat:
        _check(
            case.stratified and case.matching and request.get("schedule") == reuse.VERSION,
            "continuation version",
        )
    elif case.matching:
        _check(
            case.stratified and request.get("schedule") == strata.MATCHED_VERSION,
            "matching version",
        )
    elif "schedule" in request:
        _check(case.stratified and request["schedule"] == strata.VERSION, "stratum version")


def origins(c, jobs, used):
    """Trace each worker's continuation back to a delivered first draw."""
    draws = {}
    by_id = {r["address"]: r for r in jobs}
    _check(len(jobs) == len(by_id) and used <= by_id.keys(), "duplicate or missing graph receipt")
    for address, r in sorted(by_id.items()):
        root = r.get("origin", address)
        part = r.get("part", 0)
        if "origin" in r or "part" in r:
            _check(c.repeat, "unexpected continuation")
            _check(
                type(root) is int
                and root < address
                and type(part) is int
                and 1 <= part < 4
                and (root, part) not in draws
                and r["group"] == "typed"
                and r["classes"] == 2,
                "invalid continuation",
            )
            previous = draws.get((root, part - 1))
            _check(
                previous
                and previous["address"] in used
                and previous["status"] == "accepted"
                and previous["group"] == "typed"
                and previous["classes"] == 2
                and previous["rows"] == r["rows"] == 4096
                and previous["selected"] == r["balance"],
                "missing or mismatched parent",
            )
            _check(previous["worker"] == r["worker"], "continuation on wrong worker")
        draws[root, part] = r
    counts = Counter(root for (root, _), r in draws.items() if r["address"] in used)
    return dict(
        distinct_sources=len(counts),
        distinct_graphs=sum(by_id[i]["group"] != "equal" for i in counts),
        reused=len(used) - len(counts),
        max_uses=max(counts.values(), default=0),
    )


def _match_plan(c, jobs):
    # Retries get a new address but must keep the original slot, source and class.
    plan = Plan(c.rows, offset=c.offset, stratified=getattr(c, "stratified", False))
    seen = set()
    for r in jobs:
        s = r["slot"]
        j = plan.issue(s)
        _check((j.group, j.classes) == (r["group"], r["classes"]), "role changed")
        _check(getattr(j, "balance", None) == r.get("balance"), "binary stratum changed")
        if getattr(c, "matching", False) and r.get("balance"):
            allowed = r.get("eligible")
            _check(allowed in ("rare", "other", "either"), "missing eligibility")
            if r.get("status") == "accepted":
                n = r["min_class"]
                t = "rare" if n <= 612 else "other"
                _check(
                    32 <= n <= 1536 and t == r.get("selected") and allowed in (t, "either"),
                    "minority stratum",
                )
        else:
            _check("selected" not in r and "eligible" not in r, "unexpected role match")
        address = r["address"]
        _check(address not in seen, "address reused")
        seen.add(address)
    # Completion order varies. All addresses issued by each counter must be present.
    expected = set(range(c.offset, plan.equal))
    expected.update(range(10**9 + c.offset, 10**9 + plan.graph))
    _check(seen == expected, "missing or foreign proposal")
    return seen


def _batches(c, sections, accepted, rate):
    used = []
    remaining = set(accepted)
    prior = 0.0
    blocked = 0.0
    for i, b in enumerate(sections["batch"], 1):
        ids = b["slots"]
        _check(i == b["number"] and len(ids) == c.batch, "batch order or shape")
        _check(len(set(ids)) == c.batch and remaining.issuperset(ids), "missing or duplicate slot")
        _check(len({bool(accepted[j]["classes"]) for j in ids}) == 1, "mixed task heads")
        _check(len(b["totals"]) == 3 and all(map(math.isfinite, b["totals"])), "nonfinite data")
        _check(math.isclose(b["time"] - prior, b["wait"], abs_tol=1e-6), "batch wait")
        _check(-1e-6 <= b["input_wait"] <= b["wait"] + 1e-6, "input wait")
        prior = b["time"] + c.batch / rate
        blocked += b["input_wait"]
        used.extend(accepted[j] for j in ids)
        remaining.difference_update(ids)
    unused = sections["unused"]
    _check(
        len(remaining) == len(unused) and {r["slot"] for r in unused} == remaining, "unused slots"
    )
    _check(all(accepted[r["slot"]]["address"] == r["address"] for r in unused), "unused address")
    return used, blocked, prior


def _roles(items):
    return Counter((r["group"], bool(r["classes"])) for r in items)


def verify_trial(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["section"]].append(r)
    first = _one(by, "case")
    c = Case(**{f.name: first[f.name] for f in fields(Case)})
    _check(all(r["rows"] == c.rows and r["trial"] == c.name for r in rows), "trial identity")
    _check(first["memory"] == c.memory and c.workers + 1 <= 64, "worker limits")
    _check(
        set(by) <= {"case", "cold", "attempt", "batch", "delivery", "pending", "unused", "drain"},
        "unknown event or handoff failure",
    )
    cold, summary, end = (_one(by, name) for name in ("cold", "delivery", "drain"))
    attempts = by["attempt"]
    all_jobs = attempts + by["pending"]
    _match_plan(c, all_jobs)
    counts = Counter(r["status"] for r in attempts)
    _check(
        dict(counts) == end["outcomes"]
        and Counter(cold["outcomes"]) + Counter(summary["outcomes"]) == counts,
        "outcomes",
    )
    accepted = {}
    for r in attempts:
        _check(
            0 <= r["worker"] < c.workers and r["spare"] == (r["slot"] >= c.count), "worker or spare"
        )
        _check(
            r["status"] in ("accepted", "refused", "timeout", "memory", "error", "crash"),
            "outcome type",
        )
        _check(r.get("fit_rows", 0) <= 4096 and r.get("routing_rows", 0) <= 4096, "fit cap")
        if r["status"] != "accepted":
            _check(bool(r.get("reason")), "unexplained refusal")
            continue
        _check(r["slot"] not in accepted, "duplicate accepted slot")
        _check(
            r["fit_rows"] == min(context_size(c.rows), 4096) and r["oob"] == "accepted",
            "fit or filter",
        )
        accepted[r["slot"]] = r

    rate = tables_per_second(c.rows, 512, c.mfu)
    served, blocked, last = _batches(c, by, accepted, rate)
    n = len(served)
    _check(
        summary["count"] == summary["received_tables"] == n and c.count == summary["requested"],
        "delivery count",
    )
    _check(
        summary["max_prefetch_batches"] <= 2
        and first["prime_batches"] <= 2
        and cold["ready"] < 3 * c.batch,
        "prefetch",
    )
    _check(
        math.isclose(rate, summary["rate"]) and math.isclose(n / rate, summary["nominal_s"]),
        "demand",
    )
    elapsed = summary["elapsed"]
    _check(
        elapsed > 0 and elapsed >= last - 1e-6 and end["wall"] + 1e-6 >= elapsed + cold["cold_s"],
        "wait clock",
    )
    wait = 1 - n / rate / elapsed
    _check(math.isclose(wait, summary["wait_fraction"], abs_tol=1e-8), "total wait")
    if summary["status"] == "complete":
        _check(
            math.isclose(blocked / elapsed, summary["input_wait_fraction"], abs_tol=1e-8),
            "input wait",
        )
    groups = Counter(r["group"] for r in served)
    tasks = Counter("classification" if r["classes"] else "regression" for r in served)
    _check(dict(groups) == summary["groups"] and dict(tasks) == summary["tasks"], "delivered mix")
    schedule = Plan(c.rows, offset=c.offset)
    expected = _roles(vars(schedule.issue(i)) for i in range(c.count))
    if n == c.count:
        _check(_roles(served) == expected, "role quotas")
    passed = (
        n == c.count
        and summary["status"] == "complete"
        and wait < 0.05
        and elapsed + cold["cold_s"] <= c.limit
        and not counts["error"]
        and not counts["crash"]
    )
    _check(passed == summary["passed"], "reported verdict")
    active = [r["active"] for r in served]
    return dict(
        trial=c.name,
        rows=c.rows,
        width=512,
        mfu=c.mfu,
        workers=c.workers,
        batch=c.batch,
        requested=c.count,
        delivered=n,
        graph=n - groups["equal"],
        equal=groups["equal"],
        classification=tasks["classification"],
        target_per_s=rate,
        delivered_per_s=n / elapsed,
        elapsed_s=elapsed,
        cold_s=cold["cold_s"],
        wait_pct=100 * wait,
        input_wait_pct=100 * summary["input_wait_fraction"],
        attempts=len(attempts),
        refused=counts["refused"],
        memory=counts["memory"],
        timeout=counts["timeout"],
        errors=counts["error"] + counts["crash"],
        pending=len(by["pending"]),
        unused=len(by["unused"]),
        median_active=statistics.median(active) if active else None,
        all_active=active.count(512),
        max_worker_rss_kib=max((r.get("peak_kib", 0) for r in attempts), default=0),
        passed=passed,
    )


def verify_all(events):
    trials = defaultdict(list)
    seen = set()
    for row in events:
        if row["section"] in ("host", "end"):
            continue
        if row["section"] in ("pending", "attempt"):
            _check(row["address"] not in seen, "address repeated across trials")
            seen.add(row["address"])
        trials[row["trial"]].append(row)
    expected = cases("soak")
    _check(list(trials) == [c.name for c in expected], "incomplete soak")
    for c in expected:
        first = trials[c.name][0]
        _check(all(first[k] == v for k, v in vars(c).items()), "unexpected demand plan")
    return [verify_trial(rows) for rows in trials.values()]

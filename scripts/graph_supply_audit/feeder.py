"""Audit timed, overlapping A100 training, including every accumulated table."""

import math
from collections import Counter, defaultdict
from dataclasses import asdict

from graph_supply import demand, reuse, step_feeder

from . import delivery, sweep
from .clocks import check, close, device_span, verify_wait


def receipts(case, rows, stats):
    """Expand microbatches for independent per-table reconciliation."""
    check(len(rows) * case.batch == case.count, "feeder duration")
    pending = Counter()
    steps = Counter()
    remaining = step_feeder.heads(case)
    work = 0
    inputs = []
    for i, r in enumerate(rows, 1):
        ids = r["addresses"]
        slots = r["slots"]
        cls = r["classification"]
        check(
            type(cls) is bool
            and r["step"] == i
            and r["count"] == case.batch
            and len(slots) == len(ids) == case.batch
            and ids[0] == r["address"]
            and slots[0] == r["slot"],
            "feeder batch",
        )
        check(
            r["pinned"] is True and 0 <= r["full_copy_s"] < math.inf and r["train_s"] > 0,
            "pinned copy",
        )
        check(
            0 <= r["loss"] < math.inf and 0 < r["allocated_gib"] <= r["peak_gib"] <= 82,
            "training loss or memory",
        )
        remaining[cls] -= case.batch
        pending[cls] += case.batch
        stepped = pending[cls] >= case.target or not remaining[cls]
        check(
            remaining[cls] >= 0 and r["window"] == pending[cls] and r["stepped"] is stepped,
            "accumulation weight",
        )
        if stepped:
            check(0 <= r["grad_norm"] < math.inf, "optimizer norm")
            pending[cls] = 0
            steps[cls] += 1
        else:
            check(r["grad_norm"] is None, "unexpected optimizer norm")
        check(r["optimizer_step"] == steps[cls], "optimizer counter")
        if getattr(case, "measured_lookup", False):
            work += 3 * demand.batch_forward_flops(
                case.rows,
                512,
                demand.context_size(case.rows),
                cls,
                case.batch,
                case.plan.options()["schedule"],
            )
        else:
            work += (
                3
                * case.batch
                * demand.forward_flops(
                    case.rows, 512, demand.context_size(case.rows), cls, pooled=True
                )
            )
        for j, (slot, addr) in enumerate(zip(slots, ids, strict=True)):
            inputs.append(
                dict(
                    slot=slot,
                    address=addr,
                    classification=cls,
                    group=r["group"] if j == 0 else None,
                )
            )
    check(
        not any(pending.values())
        and not any(remaining.values())
        and sum(steps.values()) == stats["updates"],
        "incomplete windows",
    )
    check(
        stats["tables"] == case.count
        and stats["classification"] == step_feeder.heads(case)[True]
        and stats["regression"] == step_feeder.heads(case)[False],
        "feeder head counts",
    )
    seconds = stats["seconds"]
    check(
        seconds > 0
        and work == stats["flops"]
        and close(work / (seconds * 312e12), stats["mfu"])
        and close(case.count / seconds, stats["tables_per_second"]),
        "feeder MFU",
    )
    check(
        close(stats["peak_gib"], max(r["peak_gib"] for r in rows))
        and close(stats["full_copy_s"], sum(r["full_copy_s"] for r in rows)),
        "allocation or copy time",
    )
    return inputs


def section(case, header, groups, stats, reconcile):
    check(
        all(header[k] == v for k, v in asdict(case).items())
        and header["plan"] == asdict(case.plan)
        and (
            not isinstance(case, step_feeder.Measured)
            or header.get("equal_version") == "equal-weight-512-fp32-v6"
        )
        and header["schedule"] == (reuse.VERSION if case.repeat else "tall")
        and header["graph_version"] == "graph-scm-fp32-4096-v7"
        and header["target"] == case.target
        and stats["stage"] == case.stage
        and stats["status"] == "complete",
        "stage setup",
    )
    cold = delivery._one(groups, "cold")
    check(close(cold["seconds"], stats["cold_s"]) and cold["ready"] < 3 * case.batch, "cold start")
    rows = groups["update"]
    verify_wait(cold["start"], rows, stats)
    items = receipts(case, rows, stats)
    labels = {r["address"]: r["group"] for r in groups["attempt"]}
    for item in items:
        if item["group"] is None:
            item["group"] = labels[item["address"]]
    attempts, counts, used, origins = reconcile(case, groups, items, stats)
    check(
        all(
            r["oob"] == "accepted" and r["fit_rows"] == min(4096, demand.context_size(case.rows))
            for r in used
        ),
        "uncertified training input",
    )
    check(all(r["status"] == "accepted" or r.get("reason") for r in attempts), "hidden refusal")
    return dict(
        stage=case.stage,
        rows=case.rows,
        width=512,
        batch=case.batch,
        workers=case.workers,
        tables=case.count,
        classification=stats["classification"],
        regression=stats["regression"],
        updates=stats["updates"],
        attempts=len(attempts),
        accepted=counts["accepted"],
        refused=counts["refused"],
        memory=counts["memory"],
        timeout=counts["timeout"],
        pending=len(groups["pending"]),
        unused=len(groups["unused"]),
        equal=sum(r["group"] == "equal" for r in used),
        **origins,
        cold_s=stats["cold_s"],
        seconds=stats["seconds"],
        **device_span(rows, stats["seconds"], required=header.get("recorded_spans", False)),
        tables_s=stats["tables_per_second"],
        input_s=stats["input_s"],
        transfer_s=stats["transfer_s"],
        full_copy_s=stats["full_copy_s"],
        wait_pct=100 * stats["wait_fraction"],
        mfu_pct=100 * stats["mfu"],
        peak_gib=stats["peak_gib"],
    )


def results(events, reconcile, *, phase="feeder"):
    sweep.verify_dispatch(events)
    result = []
    live = events["live"]
    for case, requested, stats in zip(step_feeder.cases(phase), events["case"], live, strict=True):
        groups = defaultdict(list)
        for row in events["feeder-" + case.stage]:
            e = row["event"]
            groups[e["section"]].append(e)
        result.append(section(case, requested, groups, stats, reconcile))
    totals = delivery._one(events, "feeder")
    seconds = sum(r["seconds"] for r in live)
    work = sum(r["flops"] for r in live)
    wait = sum(r["wait_s"] for r in live)
    passed = seconds >= 900 and all(
        r["wait_pct"] < 5 and r["mfu_pct"] >= 30 and r["peak_gib"] <= 72 for r in result
    )
    check(
        totals["status"] == "complete"
        and totals["passed"] is passed
        and totals["flops"] == work
        and close(totals["seconds"], seconds)
        and close(totals["wait_s"], wait)
        and close(totals["mfu"], work / (seconds * 312e12))
        and close(totals["wait_fraction"], wait / seconds)
        and totals["wall_s"] >= seconds + sum(r["cold_s"] for r in live),
        "feeder verdict",
    )
    return result, dict(
        tables=sum(r["tables"] for r in result),
        updates=sum(r["updates"] for r in result),
        wall_s=totals["wall_s"],
        seconds=seconds,
        **device_span(result, seconds),
        flops=work,
        wait_s=wait,
        wait_pct=100 * wait / seconds,
        mfu_pct=100 * work / (seconds * 312e12),
        passed=passed,
    )

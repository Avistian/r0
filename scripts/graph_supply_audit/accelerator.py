"""Audit only measured A100 optimizer updates. Never substitute a producer clock."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from graph_supply import a100, gpu_budget, live_training, modal_a100, stream, transfer

from . import delivery, precision, receipt, report
from .clocks import check, clock, close, verify_wait


def load(root):
    phase = json.loads((root / "reservation.json").read_text())["phase"]
    info, events, bill = receipt.packet(root, phase, gpu_budget, modal_a100.PAYLOAD)
    groups = defaultdict(list)
    for event in events:
        groups[event["section"]].append(event)
    host = delivery._one(groups, "host")
    hardware = delivery._one(groups, "device")
    limit = gpu_budget.resources(phase)
    check(bill["resources"] == json.loads(json.dumps(limit)), "allocation")
    check(
        Decimal(bill["gpu_total_usd"]) <= gpu_budget.ADDITIONAL
        and Decimal(bill["prior_usd"]) + Decimal(bill["gpu_total_usd"])
        == Decimal(bill["gross_usd"]),
        "budget",
    )
    check(
        host["phase"] == phase
        and host["affinity"] == limit["cpu"][1]
        and host["threads"] == 1
        and host["pools"]
        and all(n == 1 for _, n in host["pools"]),
        "CPU",
    )
    a100.verify_device(
        hardware["count"], hardware["gpu"], hardware["bytes"], hardware["precision"] == "bf16"
    )
    check(
        host["cuda"]
        and hardware["peak"] == 312e12
        and hardware["layout"] == "v2"
        and hardware["profile"] == "paper"
        and hardware["optimizer"]
        == (
            "adamw-fused"
            if phase
            in (
                "sweep",
                "feeder",
                "law",
                "packed24",
                "candidate",
                *gpu_budget.STREAM,
                *gpu_budget.LONG,
            )
            else "muon-v2-fp32"
        ),
        "learner",
    )
    check(
        groups["warmup"]
        and all(
            w["dtype"] == "torch.bfloat16" and math.isfinite(w["loss"]) for w in groups["warmup"]
        ),
        "precision",
    )
    return dict(**info, gpu=hardware["gpu"]), groups


def summary(phase, case, stats, *, peak, head, cold=None):
    check(0 < peak <= 82, "peak allocation")
    return dict(
        phase=phase,
        case=case.name,
        rows=case.rows,
        width=512,
        head=head,
        updates=stats["tables"],
        seconds=stats["seconds"],
        tables_per_second=stats["tables_per_second"],
        tflops=stats["tflops"],
        mfu_pct=100 * stats["mfu"],
        peak_gib=peak,
        cold_s=cold,
        input_s=stats.get("input_s"),
        transfer_s=stats.get("transfer_s"),
        wait_pct=100 * stats["wait_fraction"] if cold is not None else None,
        wait_passed=stats.get("wait_passed"),
        meets_30=stats["mfu"] >= 0.3,
    )


def resident(phase, groups):
    cases = a100.cases_for(phase)
    check(len(cases) == len(groups["resident"]), "case count")
    for c, r in zip(cases, groups["resident"], strict=True):
        check(
            (r["name"], r["address"], r["rows"], r["width"], r["classification_head"])
            == (c.name, a100.request(c).address, c.rows, 512, c.classification),
            "shape or address",
        )
        check(r["status"] == "complete" and len(r["updates"]) == c.steps, "incomplete case")
        check(sum(w["name"] == c.name for w in groups["warmup"]) == c.warmup, "warmup count")
        check((r.get("pooled", False), r.get("packed", False)) == (c.pooled, c.packed), "schedule")
        clock(r["updates"], r, c.rows, first=c.warmup + 1, pooled=c.pooled)
        check(all(it["classification"] == c.classification for it in r["updates"]), "head")
        yield summary(
            phase,
            c,
            r,
            peak=r["peak_gib"],
            head="classification" if c.classification else "regression",
        )


def balance(c, rows):
    """Use delivered counts, including the actual observed binary support."""
    from graph_supply import strata

    roles = Counter()
    for r in rows:
        t = r.get("balance")
        if r["group"] == "typed" and r["classes"] == 2:
            if c.matching:
                t = r.get("selected")
                check(r.get("eligible") in ("either", t), "binary eligibility")
            n = r["min_class"]
            check(
                r["fit_rows"] == 3072
                and 32 <= n <= 1536
                and t == ("rare" if n <= 612 else "other"),
                "minority stratum",
            )
        roles[r["group"], r["classes"], t] += 1
    check(roles == strata.quotas(c.count), "incorrect cell counts")
    return roles


def reconcile(c, groups, items, stats):
    attempts = groups["attempt"]
    delivery._match_plan(c, attempts + groups["pending"])
    counts = Counter(r["status"] for r in attempts)
    check(
        counts == stats["outcomes"] and not counts["error"] and not counts["crash"],
        "producer verdict",
    )
    accepted = {r["address"]: r for r in attempts if r["status"] == "accepted"}
    check(len({r["slot"] for r in items}) == c.count, "duplicate slot")
    used = []
    for row in items:
        r = accepted.pop(row["address"], None)
        check(
            r
            and r["slot"] == row["slot"]
            and r["group"] == row["group"]
            and bool(r["classes"]) == row["classification"]
            and r["rows"] == c.rows,
            "input identity",
        )
        check(0 < r["active"] <= 512 and r["fit_rows"] <= 4096, "table shape or fitting support")
        used.append(r)
    check(
        len(accepted) == len(groups["unused"])
        and set(accepted) == {u["address"] for u in groups["unused"]},
        "unused inputs",
    )
    if c.stratified:
        balance(c, used)
    else:
        check(delivery._roles(used) == stream.quotas(c.count, tall=c.rows > 4096), "mix or tasks")
    origins = delivery.origins(c, attempts + groups["pending"], {r["address"] for r in used})
    return attempts, counts, used, origins


def live(phase, groups):
    c = live_training.configuration(phase)
    req = delivery._one(groups, "case")
    delivery.require_schedule(c, req)
    check(all(req.get(key, False) == v for key, v in asdict(c).items()), "unexpected live case")
    check(len(groups["warmup"]) == 2 and len(groups["proposal"]) == 2, "warmup")
    cold = delivery._one(groups, "cold")
    stats = delivery._one(groups, "live")
    items = groups["update"]
    check(
        stats["status"] == "complete" and len(items) == c.count and c.workers + 2 <= 64,
        "incomplete training",
    )
    check(close(cold["seconds"], stats["cold_s"]), "cold fill")
    attempts, counts, used, origins = reconcile(c, groups, items, stats)
    clock(items, stats, c.rows, first=1, pooled=c.pooled)
    verify_wait(cold["start"], items, stats)
    check(
        (stats["mfu"] >= 0.3) is stats["meets_30"] and (stats["mfu"] >= 0.5) is stats["meets_50"],
        "utilization verdict",
    )
    basis = next(s for s in a100.stage_cases() if s.rows == c.rows)
    result = summary(
        phase,
        basis,
        stats,
        peak=max(r["peak_gib"] for r in items),
        cold=stats["cold_s"],
        head="mixed",
    )
    result["case"] = f"{c.rows}-pooled" if c.pooled else f"{c.rows}-live"
    groups_used = Counter(r["group"] for r in used)
    ledger = dict(
        phase=phase,
        rows=c.rows,
        workers=c.workers,
        attempts=len(attempts),
        accepted=counts["accepted"],
        refused=counts["refused"],
        memory=counts["memory"],
        timeout=counts["timeout"],
        unused=len(groups["unused"]),
        pending=len(groups["pending"]),
        delivered=len(used),
        **origins,
        rematched=sum(r["selected"] != r["balance"] for r in used if "selected" in r),
        typed_binary=sum(r["group"] == "typed" and r["classes"] == 2 for r in used),
        minority_32_612=sum(
            r["group"] == "typed" and r["classes"] == 2 and 32 <= r["min_class"] <= 612
            for r in used
        ),
        classification=stats["classification"],
        regression=stats["regression"],
        **{g: groups_used[g] for g in ("typed", "native", "history", "nine-wide", "equal")},
    )
    return result, ledger


def attention_table(groups):
    from graph_supply import attention

    tests = groups["attention"]
    expected = {
        (name, kernel)
        for name in attention.SHAPES
        for kernel in ("FLASH_ATTENTION", "CUDNN_ATTENTION", "EFFICIENT_ATTENTION")
    }
    check(
        len(tests) == len(expected) and {(r["case"], r["kernel"]) for r in tests} == expected,
        "attention kernel set",
    )
    for r in tests:
        check(
            tuple(r["shape"]) == attention.SHAPES[r["case"]] and r["count"] == 8, "attention shape"
        )
        if r["status"] == "complete":
            check(
                math.isfinite(r["seconds"])
                and r["seconds"] > 0
                and len(r["relative"]) == 4
                and all(0 <= k < math.inf for k in r["relative"]),
                "attention timings or errors",
            )
            if r["kernel"] == "FLASH_ATTENTION":
                check(max(r["relative"]) == 0, "attention reference")
        else:
            check(r["status"] == "refused" and r["reason"], "unexplained kernel status")
        yield dict(
            case=r["case"],
            kernel=r["kernel"],
            status=r["status"],
            iterations=r["count"],
            ms=r["seconds"] * 1000 if "seconds" in r else None,
            max_relative=max(r["relative"]) if "relative" in r else None,
            reason=r.get("reason"),
        )


def batch_record(phase, case, row, warmup):
    size = case.batch_size
    base = dict(
        phase=phase,
        case=case.name,
        rows=case.rows,
        width=512,
        batch=size,
        tile=case.column_tile,
        status=row["status"],
        peak_gib=row["peak_gib"],
    )
    check(0 < base["peak_gib"] <= 82, "batch peak memory")
    if row["status"] == "oom":
        check(
            row["reason"]
            and all(k not in row for k in ("tables_per_second", "mfu", "updates", "flops")),
            "oom throughput",
        )
        return dict(
            **base, updates=None, tables=None, seconds=None, tables_per_second=None, mfu_pct=None
        )
    check(row["status"] == "complete" and len(row["updates"]) == case.steps, "incomplete batch")
    check(
        [w["step"] for w in warmup] == list(range(1, case.warmup + 1))
        and all(w["count"] == size for w in warmup),
        "batch warmup",
    )
    clock(row["updates"], row, case.rows, first=case.warmup + 1, pooled=True, batch_size=size)
    check(row["regression"] == 0 and row["tables"] == size * case.steps, "batch size")
    return dict(
        **base,
        updates=case.steps,
        tables=row["tables"],
        seconds=row["seconds"],
        tables_per_second=row["tables_per_second"],
        mfu_pct=100 * row["mfu"],
    )


def batches(phase, groups):
    from graph_supply import batching

    tasks = batching.requests(phase)
    check(
        len(tasks) == 4 and len({j.address for j in tasks}) == 4 and len(groups["proposal"]) == 4,
        "physical batch inputs",
    )
    for j, r in zip(tasks, groups["proposal"], strict=True):
        check(
            r["status"] == "accepted" and all(r[k] == v for k, v in vars(j).items()),
            "batch proposal address",
        )
    cases = batching.cases(phase)
    check(len(groups["batch_size"]) == len(cases), "missing batch size")
    for c, r in zip(cases, groups["batch_size"], strict=True):
        # Archived batch sweeps predate the optional BF16 activation grid.
        actual = {"bf16_grid": False, **r, "classification": r.get("classification_head")}
        check(
            all(k in actual and actual[k] == v for k, v in vars(c).items()),
            "batch settings",
        )
        yield batch_record(phase, c, r, [w for w in groups["warmup"] if w["name"] == c.name])


def transfers(name, events, gpu):
    case = transfer.CASES[name]
    groups = defaultdict(list)
    for r in events:
        event = r["event"]
        groups[event["section"]].append(event)
    req = delivery._one(groups, "case")
    delivery.require_schedule(case, req)
    check(
        all(req.get(k, False) == v for k, v in vars(case).items()) and case.workers + 2 <= 64,
        "transfer setup",
    )
    check(delivery._one(groups, "device")["gpu"] == gpu, "different transfer device")
    cold = delivery._one(groups, "cold")
    stats = delivery._one(groups, "delivery")
    check(
        stats["status"] == "complete" and "mfu" not in stats and stats["tables"] == case.count,
        "transfers",
    )
    check(close(stats["cold_s"], cold["seconds"]), "transfer fill time")
    rows = groups["copy"]
    check(len(rows) == case.count and not groups["update"], "transfer count")
    for step, r in enumerate(rows, 1):
        check(
            r["step"] == step
            and r["count"] == 1
            and "loss" not in r
            and r["paced_s"] + 1e-8 >= 1 / case.rate,
            "transfer interval",
        )
    verify_wait(cold["start"], [dict(r, train_s=r["paced_s"]) for r in rows], stats)
    attempts, counts, used, origins = reconcile(case, groups, rows, stats)
    elapsed = stats["seconds"]
    overrun = max(0, 1 - case.count / case.rate / elapsed)
    check(
        close(overrun, stats["overrun_fraction"])
        and close(case.rate, stats["target_per_second"])
        and close(case.count / elapsed, stats["tables_per_second"]),
        "transfer clock",
    )
    check(stats["passed"] is (max(overrun, stats["wait_fraction"]) < 0.05), "transfer verdict")
    return dict(
        phase=name,
        rows=case.rows,
        width=512,
        workers=case.workers,
        target=case.target,
        count=case.count,
        equal=sum(r["group"] == "equal" for r in used),
        **origins,
        rematched=sum(r["selected"] != r["balance"] for r in used if "selected" in r),
        typed_binary=sum(r["group"] == "typed" and r["classes"] == 2 for r in used),
        minority_32_612=sum(
            r["group"] == "typed" and r["classes"] == 2 and 32 <= r["min_class"] <= 612
            for r in used
        ),
        attempts=len(attempts),
        accepted=counts["accepted"],
        refused=counts["refused"],
        memory=counts["memory"],
        timeout=counts["timeout"],
        unused=len(groups["unused"]),
        pending=len(groups["pending"]),
        target_per_second=case.rate,
        delivered_per_second=stats["tables_per_second"],
        seconds=elapsed,
        cold_s=stats["cold_s"],
        input_s=stats["input_s"],
        transfer_s=stats["transfer_s"],
        wait_pct=100 * stats["wait_fraction"],
        overrun_pct=100 * overrun,
        passed=stats["passed"],
    )


def build(roots, out):
    info = []
    rates = []
    counts = []
    kernels = []
    attention = []
    measurements = []
    storage = []
    shapes = []
    paced = []
    variables = []
    swept = []
    sweep_totals = []
    feed = []
    feed_totals = []
    law = candidate_tables = None
    seen = set()
    for root in roots:
        packet, groups = load(root)
        phase = packet["phase"]
        check(phase not in seen, "duplicate phase")
        seen.add(phase)
        info.append(packet)
        if phase in ("resident", "stages", "operators", "storage"):
            rates.extend(resident(phase, groups))
            if phase == "storage":
                storage.extend(precision.pairs(groups))
            if phase == "operators":
                attention.extend(attention_table(groups))
            if phase == "resident":
                profile = delivery._one(groups, "profile")
                kernels.extend(
                    dict(case=profile["name"], **op)
                    for op in profile["device"]
                    if op["operator"].startswith("aten::")
                )
        elif phase == "candidate":
            from . import candidate

            candidate_tables = (*candidate.results(groups), groups["admission"])
        elif phase == "law":
            from . import law_sweep

            law = law_sweep.results(groups)
        elif phase == "feeder":
            from . import feeder

            rows, summary_row = feeder.results(groups, reconcile)
            feed.extend(rows)
            feed_totals.append(summary_row)
        elif phase == "sweep":
            from . import sweep

            records, total = sweep.results(phase, groups)
            swept.extend(records)
            sweep_totals.append(total)
        elif phase in ("sizes", "lengths", "coverage"):
            from . import sizes

            shapes.extend(sizes.results(phase, groups, clock))
        elif phase in (
            "variable16",
            "variable24",
            "variable32",
            "shared24",
            "packed24",
            *gpu_budget.STREAM,
            *gpu_budget.LONG,
        ):
            from . import variable

            variables.append(variable.results(phase, groups))
        elif phase in ("batch4", "batch25", "batch60"):
            measurements.extend(batches(phase, groups))
        else:
            result, sources = live(phase, groups)
            rates.append(result)
            counts.append(sources)
            for name in transfer.followups(phase):
                paced.append(transfers(name, groups[name], packet["gpu"]))
    out.mkdir(parents=True, exist_ok=False)
    if candidate_tables:
        names = ("checkpoint-pair", "candidates", "candidate-shapes", "alias")
        for key, rows in zip(names, candidate_tables, strict=True):
            report._write(out, key, rows)
    if rates:
        report._write(out, "accelerator", rates)
    if law:
        report._write(out, "law", law[0])
        report._write(out, "law-summary", law[1])
        report._write(out, "law-operators", law[2])
    if feed:
        report._write(out, "feeder", feed)
        report._write(out, "feeder-summary", feed_totals)
    report._write(out, "a100-packets", info)
    if swept:
        report._write(out, "sweep", swept)
        report._write(out, "sweep-summary", sweep_totals)
    if variables:
        report._write(out, "variable", variables)
    if shapes:
        report._write(out, "shapes", shapes)
    if storage:
        report._write(out, "precision", storage)
    if paced:
        report._write(out, "transfers", paced)
    if measurements:
        report._write(out, "batch-size", measurements)
    if attention:
        report._write(out, "attention", attention)
    if kernels:
        report._write(out, "a100-operators", kernels)
    if counts:
        report._write(out, "a100-sources", counts)
    extra_live = [*feed, *variables]
    complete = seen >= {"resident", "stages", "live", "live25", "live60"}
    print(f"audited={sorted(seen)} complete={complete}")
    print(
        "live input wait below 5%",
        complete
        and all(r["wait_pct"] < 5 for r in extra_live)
        and all(r["wait_passed"] for r in rates if r["head"] == "mixed"),
    )
    print(
        "live MFU at least 30%",
        complete
        and all(r["mfu_pct"] >= 30 for r in extra_live)
        and all(r["meets_30"] for r in rates if r["head"] == "mixed"),
    )
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("packets", nargs="+", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if build(args.packets, args.out) else 1)

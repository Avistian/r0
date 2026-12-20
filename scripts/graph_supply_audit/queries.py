"""Audit query reuse against a warmed, same-shape full-receiver reference."""

import math
from collections import defaultdict
from dataclasses import asdict

from graph_supply import demand, queries

from . import sweep
from .clocks import check


def results(events):
    data = list(_measurements(events))
    columns = dict.fromkeys(k for row in data for k in row)
    return [dict(columns, **row) for row in data]


def _measurements(events):
    sweep.verify_dispatch(events)
    trials = list(queries.cases())
    cases = events["query-case"]
    check(len(cases) == len(trials), "query control coverage")
    by_trial = defaultdict(list)
    for r in events["query-update"]:
        check(type(r["index"]) is int and 0 <= r["index"] < len(trials), "update index")
        by_trial[r["index"]].append(r)
    pair = {r["index"]: r for r in events["query-pair"]}
    oom = {r["index"]: r for r in events["query-oom"]}
    check(
        set(pair).isdisjoint(oom)
        and set(pair).union(oom) == set(range(len(trials)))
        and len(events["query-pair"]) + len(events["query-oom"]) == len(trials),
        "invalid paired measurements",
    )
    before = {True: 2, False: 2}
    for i, t in enumerate(trials):
        check(cases[i] == dict(section="query-case", index=i, **asdict(t)), "wrong trial")
        p = t.plan
        head = t.classification
        base = dict(
            rows=p.rows,
            width=p.width,
            batch=p.batch,
            classification=head,
            columns=p.columns,
            row_tile=p.row_tile,
            recompute=p.recompute,
            checkpoint_first=t.first,
        )
        rows = by_trial[i]
        if i in oom:
            check(not rows and oom[i]["reason"], "partial OOM control")
            yield dict(**base, status="OOM", reason=oom[i]["reason"][:120])
            continue
        a = pair[i]
        check(
            all(
                0 <= a[k] < math.inf
                for k in ("loss_ref", "loss_test", "relative_predictions", "relative_gradients")
            )
            and all(0 < a[k] <= 82 for k in ("peak_ref", "peak_test")),
            "invalid paired gradients",
        )
        check(len(rows) == 4, "incomplete query steps")
        for j, (r, compact) in enumerate(zip(rows, queries.order(i), strict=True)):
            before[head] += 1
            check(
                r["position"] == j
                and r["compact"] is compact
                and r["step"] == before[head]
                and r["classification"] is head
                and r["count"] == p.batch
                and r["flops"] == t.work(compact)
                and 0 < r["seconds"] < math.inf
                and 0 < r["peak_gib"] <= 82
                and 0 <= r["grad_norm"] < math.inf
                and 0 <= r["loss"] < math.inf,
                "query trial measurements",
            )

        def measure(compact, cases=rows):
            sides = [r for r in cases if r["compact"] is compact]
            seconds = sum(r["seconds"] for r in sides)
            mfu = 100 * sum(r["flops"] for r in sides) / (seconds * demand.PEAK)
            return seconds / 2, max(r["peak_gib"] for r in sides), mfu

        ref_s, ref_gib, ref_mfu = measure(False)
        new_s, new_gib, new_mfu = measure(True)
        yield dict(
            **base,
            status="complete",
            reason="",
            relative_predictions=a["relative_predictions"],
            relative_gradients=a["relative_gradients"],
            loss_ref=a["loss_ref"],
            loss_test=a["loss_test"],
            ref_seconds=ref_s,
            compact_seconds=new_s,
            ref_gib=ref_gib,
            compact_gib=new_gib,
            ref_mfu_pct=ref_mfu,
            compact_mfu_pct=new_mfu,
            speedup=ref_s / new_s,
            ref_peak_check=a["peak_ref"],
            compact_peak_check=a["peak_test"],
            ref_tables_s=p.batch / ref_s,
            compact_tables_s=p.batch / new_s,
        )

"""Audit the addressed native, typed and routed graph sources before any retries."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from r0.modules.generation import routing_signal

from . import forest, graph, parity, plan, routing
from .demand import ROWS
from .measure import isolate


def cases(rows, *, offset):
    schedule = plan.Plan(rows, offset=offset)
    for i in range(200 if rows == graph.SLAB else 32):
        job = schedule.issue(i)
        if job.group != "equal":
            yield job


def _reference_score(x, y, classes, n, stats):
    if not 3 <= n <= min(len(x), len(y), 4096):
        raise ValueError("unbounded router")
    # Scale the frozen 2048 / 3072 split for shorter contexts. A fixed
    # 2048-row training fold on a shorter context leaves no holdout, so the
    # reference would return a degenerate score without fitting any trees.
    train = 2048 * min(n, 3072) // 3072
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            _, score = routing_signal(
                (int(bool(classes)), (x[:n], y[:n])), train=train, context=n, fp32=True
            )
        except FloatingPointError as exc:
            raise graph.Refused("routing error arithmetic overflow") from exc
    if not np.isfinite(score):
        raise graph.Refused("nonfinite routing score")
    stats["signal"] = score
    stats["routing_rows"] = train
    return score


def _observe(job, q, data, reference):
    stats = {}
    try:
        x, y = data
        if job.group in ("history", "nine-wide"):
            x, y = routing.render(job, x, y, stats, scorer=_reference_score if reference else None)
        method = parity.gate if reference else forest.gate
        pvalue, outcome = parity._oob(q, x, y, method)
        stats.update(pvalue=pvalue, outcome=outcome)
        return (x, y), stats
    except graph.Refused as exc:
        stats["refused"] = str(exc)
    except ValueError as exc:
        if str(exc) != "filter error arithmetic overflow":
            raise
        stats["refused"] = str(exc)
    return None, stats


def paired(job, *, width=512):
    if job.group == "equal":
        raise ValueError("expected graph schedule")
    q = graph.Request(
        job.address,
        job.rows,
        plan.levels(job, width=width),
        job.classes,
        independent=job.group == "typed" or job.rows > graph.SLAB,
    )
    first, e1 = parity._sample(q, True)
    second, e2 = parity._sample(q, False)
    if first is None or second is None:
        return dict(passed=False, before_refused=e1, after_refused=e2)
    raw = parity.compare(*first, *second, q.classes, True, True)
    before, base = _observe(job, q, first, True)
    after, new = _observe(job, q, second, False)
    route_ok = all(
        base.get(k) == new.get(k)
        for k in ("response_family", "operation", "column_order", "routing_rows")
    )
    extra = dict(
        raw_pass=raw["passed"],
        raw_ks=raw["max_ks"],
        raw_class_gap=raw["class_gap"],
        signal=base.get("signal"),
        new_signal=new.get("signal"),
        reference_train=base.get("routing_rows"),
        candidate_train=new.get("routing_rows"),
        operation=base.get("operation"),
        new_operation=new.get("operation"),
        route_ok=route_ok,
        fit_rows=q.fit_rows,
    )
    if before is None or after is None:
        return dict(
            passed=False,
            before_refused=base.get("refused"),
            after_refused=new.get("refused"),
            **extra,
        )
    result = parity.compare(
        *before,
        *after,
        q.classes,
        base["outcome"] == "accepted",
        new["outcome"] == "accepted",
        masked=base.get("operation") == "masked",
    )
    result["passed"] = result["passed"] and route_ok and raw["passed"]
    return dict(pvalue=base["pvalue"], new_pvalue=new["pvalue"], **extra, **result)


def panel(rows):
    for i, n in enumerate(ROWS):
        if n in rows:
            yield from cases(n, offset=100000 + i * 10000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--memory", type=int, default=4096)
    parser.add_argument("--rows", nargs="+", type=int, choices=ROWS, default=ROWS)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    graph.install(args.upstream)
    for job, result in isolate(
        paired, panel(args.rows), workers=args.workers, timeout=args.timeout, memory=args.memory
    ):
        row = dict(version=graph.VERSION, **asdict(job), **result)
        print(json.dumps(row, allow_nan=False), flush=True)

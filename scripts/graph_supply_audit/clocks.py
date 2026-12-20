"""Cross-check recorded optimizer time and work against the learner layout."""

import math

from graph_supply import demand


def check(ok, what):
    if not ok:
        raise ValueError(f"invalid accelerator {what}")


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-8)


def device_span(rows, elapsed, *, required=False):
    """Leave historical packets without events unmeasured, even if input wait was zero."""
    if not required and not any("cuda_span_s" in r for r in rows):
        return {}
    total = 0.0
    for r in rows:
        duration = r.get("cuda_span_s")
        wall = r.get("train_s", r.get("seconds"))
        check(
            type(duration) in (float, int)
            and type(wall) in (float, int)
            and 0 < wall < math.inf
            and 0 < duration <= wall + 0.0001,
            "CUDA training interval",
        )
        total += duration
    check(0 < elapsed < math.inf and 0 < total <= elapsed + 0.0001, "CUDA span total")
    return dict(
        cuda_span_s=total,
        cuda_span_pct=100 * total / elapsed,
        span_at_least_90=total >= 0.9 * elapsed,
    )


def clock(items, stats, rows, *, first, pooled=False, batch_size=1, width=512):
    elapsed = stats["seconds"]
    check(items and math.isfinite(elapsed) and elapsed > 0, "clock interval")
    work = 0
    seconds = 0.0
    classification = 0
    for i, r in enumerate(items, first):
        cls = r["classification"]
        check(type(cls) is bool and r["step"] == i and r["count"] == batch_size, "clock update")
        check(all(0 <= r[k] < math.inf for k in ("loss", "grad_norm")), "clock loss or norm")
        duration = r.get("train_s", r.get("seconds"))
        check(duration > 0, "clock duration")
        seconds += duration
        classification += batch_size * int(cls)
        work += (
            3
            * batch_size
            * demand.forward_flops(rows, width, demand.context_size(rows), cls, pooled=pooled)
        )
    check(
        seconds <= elapsed + 1e-8 and stats["tables"] == len(items) * batch_size,
        "clock completeness",
    )
    check(
        stats["classification"] == classification
        and stats["regression"] == len(items) * batch_size - classification,
        "clock head",
    )
    check(
        work == stats["flops"]
        and close(stats["mfu"], work / (312e12 * elapsed))
        and close(stats["tables_per_second"], len(items) * batch_size / elapsed),
        "clock work",
    )


def verify_wait(start, items, stats):
    previous = start
    for r in items:
        check(min(r["input_s"], r["transfer_s"], r["wait_s"], r["train_s"]) >= 0, "wait duration")
        check(close(r["input_s"] + r["transfer_s"], r["wait_s"]), "wait handoff")
        check(close(r["finished"] - previous, r["train_s"] + r["wait_s"]), "wait interval")
        previous = r["finished"]
    check(close(previous - start, stats["seconds"]), "wait end")
    for k in ("input_s", "transfer_s", "wait_s"):
        check(close(sum(r[k] for r in items), stats[k]), "wait sum")
    wait = stats["wait_s"] / stats["seconds"]
    check(
        close(wait, stats["wait_fraction"]) and (wait < 0.05) is stats["wait_passed"],
        "wait verdict",
    )

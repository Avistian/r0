"""Plan one-shot calls with headroom, without booking any of them."""

import math
from decimal import Decimal
from itertools import groupby

from rehearsal import budget

from . import forecast, plan

LIMIT = 12_000
# Include the 90 s submission/teardown guard plus 210 s for extra work on
# cold start, evidence verification and return beyond the measured overhead.
EXTRA = 300
PILOT_TIMEOUT = 800


def _entry(items, start):
    rows, times = zip(*items, strict=True)
    total = sum(r["tables"] for r in rows)
    first = rows[0]["first"]
    active = sum(r["active_s"] for r in times)
    overhead = sum(r["overhead_s"] for r in times)
    timeout = math.ceil(forecast.stressed_seconds(active, overhead) + EXTRA)
    if first == 0:
        if timeout > PILOT_TIMEOUT or total != plan.PILOT or budget.maximum(64, PILOT_TIMEOUT) >= 2:
            raise ValueError("pilot exceeds first call allowance")
        timeout = PILOT_TIMEOUT
    if timeout > LIMIT:
        raise ValueError("window exceeds worker lifetime")
    return dict(
        stage=rows[0]["stage"],
        cursor=first - start,
        first=first,
        windows=len(rows),
        tables=total,
        active_s=active,
        overhead_s=overhead,
        timeout=timeout,
        maximum_usd=str(budget.maximum(64, timeout)),
    )


def partition(records):
    """Keep window boundaries and the pilot exact. No retry or rounding of table counts."""
    if not records or (records[0]["first"], records[0]["stage"], records[0]["tables"]) != (
        0,
        "A",
        plan.PILOT,
    ):
        raise ValueError("expected first 10000-table pilot")
    cursor = 0
    for stage, rows in groupby(records, key=lambda r: r["stage"]):
        start = cursor
        items = []
        duration = 0
        for row in rows:
            if row["first"] != cursor:
                raise ValueError("nonconsecutive segment")
            cost = forecast.calibrations()[stage].price(row)
            seconds = forecast.stressed_seconds(cost["active_s"], cost["overhead_s"])
            if items and (duration + seconds + EXTRA > LIMIT or cursor == plan.PILOT):
                yield _entry(items, start)
                items = []
                duration = 0
            items.append((row, cost))
            duration += seconds
            cursor += row["tables"]
        yield _entry(items, start)


def maximum(calls):
    return sum(Decimal(c["maximum_usd"]) for c in calls)

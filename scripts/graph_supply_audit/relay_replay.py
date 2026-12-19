"""Generate one or two genuine input windows and replay each with fewer CPU workers."""

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from graph_supply import campaign, graph, input_replay, relay
from graph_supply import variable_pool as pool

from graph_supply_audit import variable as check


def inspect(sources, *, replay=None):
    rows = []
    series = relay.Series(sources)
    case = sources[0]
    grants = () if replay is None else replay.grants
    start = time.monotonic()
    future = 0
    begun = 0
    with (
        pool.backing(case) as f,
        pool.Pages(case, f.fileno()) as pages,
        pool.Farm(
            case,
            f.fileno(),
            rows.append,
            series=series,
            replay=grants,
            strict_replay=replay is not None,
        ) as farm,
    ):
        for pos in range(len(series.groups)):
            while True:
                gid = series.pick(pos, farm.ready) if replay is None else replay.order[pos]
                if gid is not None and gid in farm.ready:
                    break
                farm.poll(start + 3600)
            g = series.groups[gid]
            record = farm.take(gid=gid)
            x = pages.read(g, record)
            x.check(len(g.slots), g.rows, g.width)
            sha = input_replay.digest(x, expected=replay.expected(gid) if replay else None)
            rows.append(dict(section="update", gid=gid, slots=g.slots, input_sha256=sha))
            if pos + 1 == series.ends[0]:
                begun = sum(
                    1
                    for r in rows
                    if r["section"] in ("attempt", "extra-attempt") and series.index(r["gid"]) > 0
                )
                future = sum(len(series.groups[i].slots) for i in farm.ready)
            farm.release(gid)
        farm.complete()
    tape = series.replay([*grants, *rows])
    for i, c in enumerate(sources):
        base = series.ends[i - 1] if i else 0
        events = [
            dict(r, gid=r["gid"] - base) for r in rows if "gid" in r and series.index(r["gid"]) == i
        ]
        attempts = [r for r in events if r["section"] == "attempt"]
        extra = [r for r in events if r["section"] == "extra-attempt"]
        order = tape.windows[i]
        overflow = campaign.verify(c, order.grants, attempts + extra)
        accepted, metrics = check.inventory(c, c.series(), attempts, overflow=overflow)
        extras = check.extras(
            c, accepted, extra, Counter(r["status"] for r in extra), overflow=overflow
        )
        print(
            json.dumps(
                dict(
                    version=input_replay.VERSION,
                    graph=graph.VERSION,
                    recipe=c.recipe,
                    offset=c.offset,
                    seed=c.seed,
                    workers=c.workers,
                    tables=c.count,
                    replay=replay is not None,
                    ordered_groups=order.order,
                    checks=[order.expected(k) for k in order.order],
                    grants=len(order.grants),
                    refused=len(attempts) - c.count,
                    windows=len(sources),
                    next_attempts=begun if i == 0 else None,
                    next_ready=future if i == 0 else None,
                    seconds_all=time.monotonic() - start,
                    **metrics,
                    **extras,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
    return tape


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--case", choices=("paired", "single", "longer", "floor"), default="paired")
    args = p.parse_args()
    graph.install(args.upstream)
    if args.case in ("paired", "floor"):
        cases = tuple(
            replace(
                pool.configuration("contextA"),
                count=200,
                seed=3670001 + i,
                pages=8,
                workers=2,
                recipe="C128" if args.case == "floor" else "C1024",
                offset=campaign.start(49_999_600 + 200 * i),
            )
            for i in range(2)
        )
    else:
        phase = "ramC" if args.case == "single" else "contextA"
        cases = (
            replace(
                pool.configuration(phase),
                count=400,
                seed=36744,
                pages=2,
                workers=3 if args.case == "single" else 2,
                offset=campaign.start(49_999_600),
            ),
        )
    original = inspect(cases)
    for case, tape in zip(cases, original.windows, strict=True):
        inspect((replace(case, workers=case.workers - 1),), replay=tape)

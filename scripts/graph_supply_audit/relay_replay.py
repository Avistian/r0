"""Generate and replay addressed input windows or retain a three-window CPU control."""

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from graph_supply import campaign, graph, input_replay, relay
from graph_supply import variable_pool as pool

from graph_supply_audit import variable as check


def retain(out, gid, batch):
    import numpy as np

    # Keep the original buffers and inverse label transforms. Pickle is never needed.
    meta = json.dumps(batch.records, allow_nan=False).encode()
    with (out / f"batch-{gid}.npz").open("xb") as f:
        np.savez(
            f,
            values=batch.values,
            support=batch.support,
            labels=batch.labels,
            records=np.frombuffer(meta, dtype=np.uint8),
        )


def inspect(sources, *, replay=None, out=None):
    rows = []
    series = relay.Series(sources)
    case = sources[0]
    grants = () if replay is None else replay.grants
    start = time.monotonic()
    future = {}
    begun = {}
    with (
        pool.backing(case, series=series) as f,
        pool.Pages(case, f.fileno(), series=series) as pages,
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
                farm.poll(start + (7200 if out else 3600))
            g = series.groups[gid]
            record = farm.take(gid=gid)
            x = pages.read(g, record)
            x.check(len(g.slots), g.rows, g.width)
            sha = input_replay.digest(x, expected=replay.expected(gid) if replay else None)
            rows.append(dict(section="update", gid=gid, slots=g.slots, input_sha256=sha))
            if out is not None:
                retain(out, gid, x)
                print(
                    f"stage=cpu_inputs group={pos + 1}/{len(series.groups)}"
                    f" gid={gid} tables={len(g.slots)}"
                    f" accepted={farm.outcomes['accepted']} refused={farm.outcomes['refused']}",
                    file=sys.stderr,
                    flush=True,
                )
            index = series.index(gid)
            if pos + 1 == series.ends[index] and index + 1 < len(sources):
                begun[index] = sum(
                    1
                    for r in rows
                    if r["section"] in ("attempt", "extra-attempt")
                    and series.index(r["gid"]) == index + 1
                )
                future[index] = sum(
                    len(series.groups[i].slots) for i in farm.ready if series.index(i) == index + 1
                )
            farm.release(gid)
        farm.complete()
    tape = series.replay(rows)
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
                    next_attempts=begun.get(i),
                    next_ready=future.get(i),
                    seconds_all=time.monotonic() - start,
                    **metrics,
                    **extras,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
    if out is not None:
        with (out / "events.jsonl").open("x") as stream:
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=stream)
    return tape


def triple():
    return tuple(
        replace(
            pool.cases("linked")[0],
            count=2000,
            seed=36752 + i,
            pages=8,
            workers=3,
            offset=campaign.start(212000 + 2000 * i),
        )
        for i in range(3)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--case", choices=("paired", "single", "longer", "floor"), default="paired")
    p.add_argument("--save-triple", type=Path)
    args = p.parse_args()
    graph.install(args.upstream)
    if args.save_triple:
        args.save_triple.mkdir(exist_ok=False, parents=True)
        inspect(triple(), out=args.save_triple)
        raise SystemExit(0)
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

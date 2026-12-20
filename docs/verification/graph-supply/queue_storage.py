"""Independently verify storage for every proposed three-window long-stage chain.

Allocate the on-disk extent with the production context manager but never force
it into RAM. Rebuild the minimum with an exhaustive search over thresholds.
Check every slot choice against the actual byte offsets used by the workers.
"""

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from check_refills import PLAN, need
from graph_supply import curriculum, relay, session_inventory
from graph_supply import variable_pool as pool
from height_cost import write


def verify(chain):
    first = chain.cases[0]
    depth = first.pages
    cap = first.page_bytes * 64
    need(depth in (96, 128), "wrong queue")
    with (
        pool.backing(first, series=chain) as file,
        pool.Pages(first, file.fileno(), series=chain) as pages,
    ):
        doc = pages.layout
        length = os.fstat(file.fileno()).st_size
        need(length == len(pages.memory) == doc.size <= cap, "wrong backing capacity")
        payload = [len(g.slots) * g.rows * 4 * (2 + g.width) for g in chain.groups]
        sizes = [((k + 4095) >> 12) << 12 for k in payload]
        optimal, stride = min((depth * s + sum(k for k in sizes if k > s), s) for s in {0, *sizes})
        need((length, doc.stride) == (optimal, stride), "nonminimal allocation")
        cursor = depth * stride
        private = 0
        for gid, (g, n) in enumerate(zip(chain.groups, sizes, strict=True)):
            shape = g.rows, g.width, len(g.slots)
            for page in range(depth):
                start = doc.position(page, gid, *shape)
                need(start == (page * stride if n <= stride else cursor), "overlapping slots")
                need(start + n <= length, "outside staging")
            if n > stride:
                cursor += n
                private += 1
        need(length == cursor, "unaccounted storage")
        return dict(
            stage=first.stage,
            seed=first.seed,
            windows=len(chain.cases),
            tables=chain.total,
            groups=len(chain.groups),
            pages=depth,
            bytes=length,
            uniform_bytes=first.page_bytes * depth,
            limit_bytes=cap,
            stride=stride,
            private=private,
            max_payload=max(payload),
        )


def run(schedule, out):
    raw = schedule.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PLAN, "wrong inventory")
    records = list(map(json.loads, raw.splitlines()))
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    jobs = list(layout.chains(12, later_width=3))
    out.mkdir()
    summary = []
    anchors = []
    for stage, phase, workers, blocks in (("B", "long25", 16, 115), ("C", "long60", 12, 34)):
        inv = session_inventory.Inventory([r for r in records if r["stage"] == stage])
        for depth in (96, 128):
            origin = replace(pool.configuration(phase), pages=depth)
            measured = verify(relay.Series([origin]))
            anchors.append(measured)
            rows = []
            cursor = 0
            for seq in jobs:
                if seq[0].stage != stage:
                    continue
                cases = [
                    replace(
                        w.case(recipe="C128M6", balanced=True, measured=True),
                        workers=workers,
                        pages=depth,
                    )
                    for w in seq
                ]
                series = relay.Series(cases)
                inv.verify(cursor, series)
                rows.append(verify(series))
                cursor += series.total
            need(cursor == inv.count and len(rows) == blocks, "incomplete chain coverage")
            peak = max(rows, key=lambda x: x["bytes"])
            need(all(r["bytes"] <= r["limit_bytes"] for r in rows), "limit exceeded")
            summary.append(
                dict(
                    stage=stage,
                    pages=depth,
                    chains=blocks,
                    tables=cursor,
                    groups=sum(r["groups"] for r in rows),
                    maximum=peak["bytes"],
                    peak_seed=peak["seed"],
                    measured_plan=measured["bytes"],
                    limit=peak["limit_bytes"],
                    uniform=peak["uniform_bytes"],
                    layout=inv.sha256,
                )
            )
            write(out, f"{stage.lower()}-staging-{depth}", rows)
            print(
                f"stage={stage} depth={depth} chains={blocks} peak_gib={peak['bytes'] / 2**30:.4f}",
                flush=True,
            )
    write(out, "staging-peaks", summary)
    write(out, "staging-control", anchors)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

"""Short CPU drill for the measured, packed B scheduler using real admitted tables."""

import sys
from dataclasses import replace
from pathlib import Path

from check_refills import need
from graph_supply import curriculum, graph, relay, variable_pool
from graph_supply_audit import soak
from refill import write


def series(measured):
    # First two consecutive 200-table blocks containing wide minority-constrained tasks.
    cases = []
    for i in (2, 3):
        w = curriculum.Window(i, "B", 49_057_200 + i * 200, 200, 3671228 + i)
        case = w.case(recipe="C128M6", balanced=True, measured=measured)
        cases.append(replace(case, pages=128, workers=3))
    return relay.Series(cases)


def run(upstream, out):
    graph.install(upstream)
    old = series(False)
    new = series(True)
    need(old.groups == new.groups and old.ends == new.ends, "changed workload")
    jobs = []
    for data in (old, new):
        c = data.cases[0]
        farm = variable_pool.Farm(c, -1, lambda _: None, series=data)
        for page in range(c.pages):
            farm._open(page)
        jobs.append([(t.gid, t.bundle.slots[0]) for t in farm.queue])
    before, after = jobs
    need(
        sorted(before) == sorted(after) and len(after) == len(set(after)) == new.total,
        "duplicate or missing task",
    )
    urgent = [
        (gid, slot)
        for gid, slot in before
        if new.groups[gid].width >= 96 and new.cases[new.index(gid)].role(slot)[2] == "rare"
    ]
    need(
        urgent
        and before != after
        and after == urgent[::-1] + [x for x in before if x not in urgent],
        "wrong dispatch",
    )
    out.mkdir()
    original = None
    for series_, name in ((old, "control"), (new, "priority")):
        folder = out / name
        folder.mkdir()
        path = folder / "supply.jsonl.gz"
        soak.supply(series_, path, original=original)
        soak.audit(series_, path, folder)
        if original is not None:
            row = soak.compare(original, path)
            write(out / "priority-match.csv", [dict(urgent=len(urgent), **row)])
            print(row, flush=True)
        original = path


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

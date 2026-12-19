"""Audit the preselected tail of the Stage A Equal-weight admission workload.

Selection uses only planned shapes, slots and class counts. Challenges
exercise one slot per window in isolation. Its first overflow page is the
first free page of that window. This may differ from a concurrent run.
"""

import argparse
import csv
import hashlib
import heapq
import json
import math
import signal
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
from pathlib import Path

from graph_supply import campaign, equal, graph, measure, variable

from . import curriculum, report


def extract(window, *, recipe="C1024"):
    if window.stage != "A":
        return []
    case = window.case(recipe=recipe)
    tasks = []
    for group in case.series():
        n, f = group.rows, group.width
        if n > max(320, f * 2) or not case.role(group.slots[0])[1]:
            continue
        for slot in group.slots:
            source, k, _ = case.role(slot)
            if source == "equal" and k > 2 and (n < k * 32 or n < 2 * f):
                tasks.append((window.index, n, f, k, slot))
    return tasks


def select(rows, count):
    """One slot per window, in descending order of classes × width / rows."""
    best = {}
    for job in rows:
        index, n, f, k, slot = job
        key = (-Fraction(k * f, n), index, slot)
        if index not in best or key < best[index][0]:
            best[index] = (key, job)
    if not 1 <= count <= len(best):
        raise ValueError("insufficient distinct windows")
    return [job for _, job in heapq.nsmallest(count, best.values())]


def height(job, mode):
    n = job[1]
    if mode == "original":
        return n
    if mode != "floor" or not 64 <= n < 192:
        raise ValueError("expected an unambiguous short-component draw")
    # Approximate the same continuous quantile from a rounded integer.
    # This is a fixed-width stress pair, not the resampled C128 schedule.
    return round(128 * math.sqrt(n / 64))


def validate_case(layout, job, *, recipe="C1024"):
    index, n, f, k, slot = job
    window = layout.at(40000 * index)
    if window.index != index or window.stage != "A":
        raise ValueError("unexpected source window")
    case = window.case(recipe=recipe)
    (g,) = [g for g in case.series() if slot in g.slots]
    if (g.rows, g.width) != (n, f) or case.role(slot) != ("equal", k, None):
        raise ValueError("incorrect shape or role")
    return case


def work(job, *, layout, out, mode, recipe):
    idx, _, f, _, slot = job
    case = validate_case(layout, job, recipe=recipe)
    n = height(job, mode)
    with (out / f"{idx}.jsonl").open("x") as sink:

        def note(record):
            print(json.dumps(record, allow_nan=False), file=sink, flush=True)
            signal.alarm(case.timeout)

        ledger = campaign.Ledger(case.offset, case.count, note)
        signal.alarm(case.timeout)
        try:
            variable.make(
                variable.Group(n, f, (slot,)),
                count=case.count,
                offset=case.offset,
                emit=note,
                overflow=ledger.grant,
            )
        except RuntimeError as exc:
            if "exhausted" in str(exc):
                return {"result": "exhausted", "reason": str(exc)}
            raise
        return {"result": "accepted", "grants": len(ledger.pages)}


def estimate(walls, lanes):
    """Ideal dispatch. Four serial probes, then independent workers, no contention or extra work."""
    if not walls or not 1 <= lanes <= 16 or any(not math.isfinite(t) or t < 0 for t in walls):
        raise ValueError("invalid worker count or wall time")
    times = [sum(walls[:4])] * lanes
    for t in walls[4:]:
        heapq.heapreplace(times, times[0] + t)
    return sum(walls), max(times)


def audit(case, job, mode, rows):
    index, base_n, width, k, slot = job
    n = height(job, mode)
    attempts = [r for r in rows if "attempt" in r]
    if not 0 < len(attempts) <= variable.LIMIT:
        raise ValueError("missing or excessive proposals")
    expected = []
    ledger = campaign.Ledger(case.offset, case.count, expected.append)
    reasons = {}
    for i, r in enumerate(attempts):
        address = campaign.address(case.offset, case.count, slot, i, ledger.grant)
        expected.append(r)
        if (
            r["attempt"],
            r["slot"],
            r["address"],
            r["rows"],
            r["width"],
            r["classes"],
            r["group"],
            r["family"],
        ) != (i, slot, address, n, width, k, "equal", equal.CONTROL.proposal(address).family):
            raise ValueError("inconsistent attempt")
        if r["status"] == "refused" and r.get("reason"):
            reason = r["reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
        elif r["status"] != "accepted" or i + 1 != len(attempts) or r.get("reason"):
            raise ValueError("invalid or out-of-order admission")
    if expected != rows:
        raise ValueError("incorrect or out-of-order grant")
    accepted = attempts[-1]["status"] == "accepted"
    if not accepted and len(attempts) != variable.LIMIT:
        raise ValueError("unfinished search")
    serial, parallel = estimate([r["wall"] for r in attempts], case.lanes)
    return dict(
        window=index,
        slot=slot,
        mode=mode,
        base_rows=base_n,
        rows=n,
        width=width,
        classes=k,
        attempts=len(attempts),
        refusals=sum(reasons.values()),
        unpredictable=reasons.get("unpredictable", 0),
        grants=len(ledger.pages),
        result="accepted" if accepted else "exhausted",
        last_family=attempts[-1]["family"],
        proposal_cpu_s=sum(r["cpu"] for r in attempts),
        proposal_wall_s=serial,
        largest_s=max(r["wall"] for r in attempts),
        lanes=case.lanes,
        parallel_s=parallel,
    )


def read(layout, paths, jobs, recipe):
    for mode, folder in paths:
        files = {f"{t[0]}.jsonl" for t in jobs}
        if files != {p.name for p in folder.glob("*.jsonl")}:
            raise ValueError("missing or extra task file")
        for task in jobs:
            case = validate_case(layout, task, recipe=recipe)
            raw = (folder / f"{task[0]}.jsonl").read_bytes()
            yield dict(
                recipe=recipe,
                **audit(case, task, mode, list(map(json.loads, raw.splitlines()))),
                sha256=hashlib.sha256(raw).hexdigest(),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("find", "original", "floor", "audit"))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3670001)
    parser.add_argument("--recipe", choices=("C1024", "C128"), default="C1024")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--floor", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    with a.inventory.open() as stream:
        layout = curriculum.validate(list(csv.DictReader(stream)), a.seed)
    if not 1 <= a.workers <= 64 or (a.recipe != "C1024" and (a.command == "floor" or a.floor)):
        parser.error("check worker count and source of paired challenge")
    if a.command == "find":
        with ProcessPoolExecutor(max_workers=a.workers) as pool, a.out.open("x") as sink:
            writer = csv.writer(sink, lineterminator="\n")
            writer.writerow(("window", "rows", "width", "classes", "slot"))
            for tasks in pool.map(partial(extract, recipe=a.recipe), layout.windows()):
                writer.writerows(tasks)
        return
    if a.candidates is None:
        parser.error("supply the selection CSV")
    with a.candidates.open() as stream:
        rows = csv.reader(stream)
        if next(rows) != ["window", "rows", "width", "classes", "slot"]:
            raise ValueError("unexpected candidate header")
        jobs = select((tuple(map(int, r)) for r in rows), a.count)
    if a.command == "audit":
        if a.original is None:
            parser.error("supply the original traces")
        paths = [("original", a.original)]
        if a.floor:
            paths.append(("floor", a.floor))
        data = list(read(layout, paths, jobs, a.recipe))
        a.out.mkdir(exist_ok=False, parents=True)
        report._write(a.out, "pressure", data)
        return int(any(r["result"] != "accepted" for r in data))
    if not a.upstream:
        parser.error("supply upstream for CPU generation")
    graph.install(a.upstream)
    a.out.mkdir(exist_ok=False, parents=True)
    print(json.dumps(jobs), flush=True)
    run = partial(work, layout=layout, out=a.out, mode=a.command, recipe=a.recipe)
    failed = False
    for job, record in measure.isolate(run, jobs, workers=a.workers, timeout=240, memory=1536):
        print(json.dumps(dict(job=job, **record)), flush=True)
        failed |= record.get("result") != "accepted"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

"""Exercise three full addressed Stage A windows without GPU or saved training rows.

Read every output and stream its digest plus every outcome to disk. A separate
pass reconciles the recorded groups and their source inventory. The consumer
runs as fast as inputs arrive. This is a CPU supply check only.
"""

import argparse
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from graph_supply import campaign, curriculum, graph, host_memory, input_replay, relay
from graph_supply import variable_pool as pool

from . import report, variable


def validate(plan, workers, pages):
    if type(workers) is not int or not 1 <= workers <= 61 or pages not in (64, 96):
        raise ValueError("invalid A resource envelope")
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    windows = next(layout.chains(3))
    original = [w.case(recipe="C128") for w in windows]
    actual = tuple(replace(c, workers=workers, pages=pages) for c in original)
    series = relay.Series(actual)
    base = 0
    for w, end, receipt, target in zip(windows, series.ends, plan, original, strict=True):
        groups = series.groups[base:end]
        if (
            receipt["shape_sha256"] != w.identity(groups, recipe="C128")
            or receipt["workers"] != target.workers
            or receipt["first"] != w.first
        ):
            raise ValueError("unmatched input plan")
        base = end
    return series


def supply(series, path):
    source = series.cases[0]
    with gzip.open(path, "xt", compresslevel=1) as log:

        def emit(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=log)

        start = time.monotonic()
        touched = Counter()
        with (
            pool.backing(source) as backing,
            pool.Pages(source, backing.fileno()) as pages,
            pool.Farm(source, backing.fileno(), emit, series=series) as farm,
        ):
            last = start
            total = 0
            for pos in range(len(series.groups)):
                while (gid := series.pick(pos, farm.ready)) is None:
                    farm.poll(start + 28800)
                g = series.groups[gid]
                raw = pages.read(g, farm.take(gid=gid))
                raw.check(len(g.slots), g.rows, g.width)
                index = series.index(gid)
                total += len(g.slots)
                touched[index] += len(g.slots)
                emit(
                    dict(
                        section="update",
                        gid=gid,
                        slots=g.slots,
                        addresses=[r["address"] for r in raw.records],
                        input_sha256=input_replay.digest(raw),
                        elapsed=time.monotonic() - start,
                    )
                )
                farm.release(gid)
                now = time.monotonic()
                if now - last >= 30 or pos + 1 == series.ends[index] or pos == 0:
                    pids = [os.getpid(), *(p.pid for _, p in farm.workers.values())]
                    host = host_memory.snapshot(
                        pos + 1, pids, os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                    )
                    emit(
                        dict(
                            section="snapshot",
                            groups=pos + 1,
                            tables=total,
                            pss=host["pss"],
                            in_flight=farm.peak_in_flight,
                            ready=farm.peak_ready_tables,
                        )
                    )
                    print(
                        f"stage=cpu_supply group={pos + 1}/{len(series.groups)} tables={total} "
                        f"refused={farm.outcomes['refused']} seconds={now - start:.1f} "
                        f"tables_s={total / (now - start):.3f} pss_bytes={host['pss']}",
                        flush=True,
                    )
                    log.flush()
                    last = now
            farm.complete()
        if any(touched[i] != c.count for i, c in enumerate(series.cases)):
            raise ValueError("missing deliveries")


def audit(series, path, out):
    summaries = []
    previous = 0.0
    base = 0
    for index, (case, end) in enumerate(zip(series.cases, series.ends, strict=True)):
        attempts = []
        extras = []
        receipt = []
        peaks = []
        cursor = 0
        with gzip.open(path, "rt") as stream:
            for r in map(json.loads, stream):
                if r["section"] == "snapshot":
                    if base < r["groups"] <= end:
                        peaks.append(r)
                    continue
                if r["section"] == "grant":
                    if r["segment"] == index:
                        r.pop("segment")
                        receipt.append(r)
                    continue
                if r["section"] == "update":
                    if series.index(cursor) != series.index(r["gid"]):
                        raise ValueError("update crossed a window boundary")
                    cursor += 1
                if series.index(r["gid"]) != index:
                    continue
                r["gid"] -= base
                if r["section"] == "attempt":
                    attempts.append(r)
                elif r["section"] == "extra-attempt":
                    extras.append(r)
                elif r["section"] == "update":
                    receipt.append(r)
                else:
                    raise ValueError("unexpected supply event")
        tape = input_replay.Schedule(case, receipt)
        overflow = campaign.verify(case, tape.grants, attempts + extras)
        accepted, results = variable.inventory(
            case, series.groups[base:end], attempts, overflow=overflow
        )
        costs = variable.extras(
            case, accepted, extras, Counter(r["status"] for r in extras), overflow=overflow
        )
        digests = hashlib.sha256()
        for row in receipt:
            if row["section"] != "update":
                continue
            if row["addresses"] != [accepted[slot]["address"] for slot in row["slots"]]:
                raise ValueError("different source reached the consumer")
            digests.update(bytes.fromhex(tape.expected(row["gid"])))
        seconds = receipt[-1]["elapsed"] - previous
        if seconds <= 0 or not peaks or peaks[-1]["groups"] != end:
            raise ValueError("incomplete supply clock")
        previous += seconds
        summaries.append(
            dict(
                index=index,
                seed=case.seed,
                offset=case.offset,
                workers=case.workers,
                pages=case.pages,
                groups=len(tape.order),
                tables=case.count,
                refused=len(attempts) - case.count,
                grants=len(tape.grants),
                **results,
                **costs,
                seconds=seconds,
                tables_s=case.count / seconds,
                worker_s=sum(r["wall"] for r in attempts + extras),
                high_water_in_flight=peaks[-1]["in_flight"],
                high_water_ready=peaks[-1]["ready"],
                sampled_pss_peak_gib=max(
                    (r["pss"] / 2**30 for r in peaks if r["pss"]), default=None
                ),
                delivered_sha256=digests.hexdigest(),
            )
        )
        base = end
    report._write(out, "cpu-supply", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--pages", type=int, required=True)
    args = p.parse_args()
    with args.windows.open() as stream:
        chosen = validate([json.loads(next(stream)) for _ in range(3)], args.workers, args.pages)
    graph.install(args.upstream)
    args.out.mkdir(parents=True, exist_ok=False)
    file = args.out / "supply.jsonl.gz"
    supply(chosen, file)
    audit(chosen, file, args.out)

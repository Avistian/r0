"""Resume the producer-time experiment from whole admitted slots only.
Never synthesize model updates, batch delivery, elapsed throughput, or input receipts.
"""

import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback
import zlib
from collections import Counter, defaultdict
from multiprocessing.connection import wait
from pathlib import Path

from graph_supply import graph, variable
from graph_supply_audit import later


def worker(pipe):
    try:
        while True:
            job = pipe.recv()
            if job is None:
                return
            case, gid, group = job

            def overflow(slot, page):
                pipe.send(("grant", (slot, page)))
                return pipe.recv()

            out = []
            variable.make(
                group,
                count=case.count,
                offset=case.offset,
                emit=out.append,
                role=case.role,
                overflow=overflow,
            )
            pipe.send(("done", out))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))


def salvage(path, series):
    compressed = path.read_bytes()
    prefix = zlib.decompressobj(31).decompress(compressed)
    rows = [json.loads(line) for line in prefix.split(b"\n")[:-1]]
    assert not any(r["section"] == "extra-attempt" for r in rows)
    grants = [r for r in rows if r["section"] == "grant"]
    slots = defaultdict(list)
    for r in rows:
        if r["section"] == "attempt":
            slots[series.index(r["gid"]), r["slot"]].append(r)
    kept = [r for seq in slots.values() if seq[-1]["status"] == "accepted" for r in seq]
    return (
        compressed,
        grants,
        kept,
        len(rows),
        sum(r["section"] == "attempt" for r in rows) - len(kept),
    )


def run(source, layout, audit, up, out, n):
    graph.install(up)
    import torch

    torch.set_num_threads(1)
    ctx = mp.get_context("fork")
    pipes = {}
    workers = []
    out.mkdir()
    for i in range(n):
        local, remote = ctx.Pipe()
        p = ctx.Process(target=worker, args=(remote,), daemon=True)
        p.start()
        remote.close()
        pipes[local] = i
        workers.append(p)
    jobs = []
    ledgers = {}
    streams = {}
    pending = Counter()
    for key in ["BHeavy", "CInitial", "CHeavy", "CTail"]:
        stage = key[0]
        mode = key[1:].lower()
        series, records = later.selected(layout, audit, stage, mode, 3, balanced=True)
        raw, grants, kept, lines, discard = salvage(
            source / ("balanced" + key) / "supply.jsonl.gz", series
        )
        loc = out / key
        loc.mkdir()
        sink = streams[key] = (loc / "service.jsonl").open("x", buffering=1)
        for row in grants + kept:
            print(json.dumps(row, separators=(",", ":")), file=sink)

        def emit(row, handle=sink):
            print(json.dumps(row, separators=(",", ":")), file=handle)

        ledgers[key] = series.ledgers(emit, grants, False)
        done = {(series.index(r["gid"]), r["slot"]) for r in kept if r["status"] == "accepted"}
        assert len(done) == sum(r["status"] == "accepted" for r in kept)
        for gid, group in enumerate(series.groups):
            j = series.index(gid)
            case = series.cases[j]
            for batch in case.bundles(group):
                assert len(batch.slots) == 1
                slot = batch.slots[0]
                if (j, slot) in done:
                    continue
                priority = (
                    group.rows * group.width**0.5 * (5 if case.role(slot)[2] == "rare" else 1)
                )
                jobs.append((priority, (key, j, case, gid, batch)))
                pending[key] += 1
        stats = dict(
            study=key,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            lines=lines,
            completed_slots=len(done),
            preserved_attempts=len(kept),
            preserved_grants=len(grants),
            dropped_partial_attempts=discard,
            restarted=pending[key],
            workers=n,
        )
        print(stats, flush=True)
        (loc / "source.json").write_text(json.dumps(stats))
    jobs.sort(key=lambda t: t[0])
    active = {}

    def submit(pipe):
        if jobs:
            _, (key, j, case, gid, batch) = jobs.pop()
            active[pipe] = (key, j, gid, batch.slots[0])
            pipe.send((case, gid, batch))
        else:
            pipe.send(None)

    for pipe in pipes:
        submit(pipe)
    t0 = last = time.monotonic()
    while active:
        for pipe in wait(active):
            key, j, gid, slot = active[pipe]
            kind, data = pipe.recv()
            if kind == "error":
                raise RuntimeError(data)
            if kind == "grant":
                assert data[0] == slot
                pipe.send(ledgers[key][j].grant(*data))
                continue
            assert kind == "done"
            assert data[-1]["status"] == "accepted"
            for r in data:
                assert r["slot"] == slot
                print(
                    json.dumps(
                        dict(section="attempt", gid=gid, worker=pipes[pipe], **r),
                        separators=(",", ":"),
                    ),
                    file=streams[key],
                )
            del active[pipe]
            pending[key] -= 1
            if time.monotonic() - last > 15 or not pending[key]:
                print(
                    "remaining",
                    dict(pending),
                    "elapsed",
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
                last = time.monotonic()
            if not pending[key]:
                streams[key].close()
            submit(pipe)
    for p in workers:
        p.join()
        assert p.exitcode == 0
    print("complete", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:6]), int(sys.argv[6]))

"""Exercise three production windows on local CPU. Nothing trains or goes to a provider."""

import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path

import torch
from graph_supply import graph, relay, variable_gpu, variable_pool
from pretrain import plan
from rehearsal import content
from threadpoolctl import threadpool_limits


def measure(layout, window, cores, unique):
    case = layout.case(window, cores=cores)
    series = relay.Series((case,))
    section = Counter()
    accepted = []
    signals = Counter()
    delivered = boundary = 0
    start = last = time.monotonic()

    def emit(row):
        nonlocal last
        section[row["section"]] += 1
        if row["section"] == "attempt":
            signals[row["status"]] += 1
            if row["status"] == "accepted":
                accepted.append(row)
        elif row["section"] == "failure":
            print("failure", row, flush=True)
        if time.monotonic() - last > 30:
            last = time.monotonic()
            print(
                f"stage=supply phase={window.stage} elapsed={last - start:.2f} "
                f"accepted={len(accepted)}/{window.count} delivered={delivered} "
                f"refused={signals['refused']}",
                flush=True,
            )

    deadline = start + 8000
    with (
        threadpool_limits(limits=1),
        variable_pool.backing(case, series=series) as buf,
        variable_pool.Farm(case, buf.fileno(), emit, series=series) as farm,
        content.BoundedPages(case, buf.fileno(), series=series, unique=unique) as pages,
    ):
        variable_gpu._prefill(farm, None, deadline, wait_for_device=False)
        cold = time.monotonic() - start
        for pos in range(len(series.groups)):
            while True:
                gid = series.pick(pos, farm.ready) if farm.board else pos
                if gid in farm.ready:
                    break
                farm.poll(deadline)
            job = farm.take(gid=gid)
            group = series.groups[gid]
            batch = pages.read(group, job)
            data = pages.prepare(batch)
            keys, _ = pages.pending.pop(gid)
            delivered += len(keys)
            if group.rows == 60000 and group.width == 512:
                print("boundary", tuple(batch.values.shape), flush=True)
                boundary += len(keys)
            del data, batch
            farm.release(gid)
        farm.complete()
        wall = time.monotonic() - start
        if delivered != window.count or delivered != len(accepted):
            raise ValueError("incomplete supply check")
        return dict(
            stage=window.stage,
            first=window.first,
            tables=delivered,
            cores=cores,
            workers=case.workers,
            groups=len(series.groups),
            prefill_s=cold,
            elapsed_s=wall,
            tps=delivered / wall,
            all_unique=len(unique.seen),
            max_worker_kib=farm.peak_kib,
            peak_ready_tables=farm.peak_ready_tables,
            outcomes=signals,
            events=section,
            counts=content.count(accepted),
            boundary=boundary,
            parent_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=10)
    parser.add_argument("--tables", type=int, choices=plan.TOTALS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph.install(args.upstream)
    layout = plan.select(args.tables)
    corpus = content.Unique()
    for stage in "ABC":
        window = next(
            w for w in layout.windows() if w.stage == stage and (stage != "C" or layout.anchors(w))
        )
        result = measure(layout, window, args.cores, corpus)
        print("measured", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

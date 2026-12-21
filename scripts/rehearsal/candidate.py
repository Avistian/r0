"""Schedule 90 / 7 / 3 at two scales without generating any tables or booking workers."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

from graph_supply import campaign, curriculum, demand

from . import budget, height, plan, sizes

COUNTS = (900_000, 70_000, 30_000)
FULL_SEED = 3670001
VERSION = "allocation-90-7-3-v1"


def windows(scale):
    if type(scale) is not int or scale not in (1, 50):
        raise ValueError("unapproved projection scale")
    if scale == 50:
        yield from curriculum.Layout(tuple(n * scale for n in COUNTS), seed=FULL_SEED).windows()
        return
    first = campaign.REHEARSAL
    index = 0
    for stage, total, step in zip("ABC", COUNTS, (40000, 2400, 1200), strict=True):
        remaining = total
        while remaining:
            n = min(remaining, 10000 if not index else step)
            yield curriculum.Window(index, stage, first, n, plan.SEED + index)
            remaining -= n
            index += 1
            first += n


def summarize(selected, *, emit=None):
    """Retain at most three windows, enough to check every permitted long-stage chain."""
    if not selected or any(
        a.end != b.first or a.stage != b.stage or a.index + 1 != b.index
        for a, b in pairwise(selected)
    ):
        raise ValueError("noncontiguous projection windows")
    counts, heights = Counter(), Counter()
    recent = []
    digest = hashlib.sha256()
    fits = True
    for w in selected:
        c = plan.case(w)
        groups = c.series()
        trial = (c, groups)
        item = height.summarize(VERSION, [trial])
        recent = recent[-2:] + [trial]
        fits = height.queues(recent) and fits
        for g in groups:
            heights[g.rows] += len(g.slots)
        digest.update(bytes.fromhex(item["shape_sha256"]))
        counts.update({k: v for k, v in item.items() if type(v) is int and k != "median_rows"})
        if emit:
            emit(w, counts["tables"])
    if counts["tables"] != sum(w.count for w in selected) or heights.total() != counts["tables"]:
        raise ValueError("incomplete projection")
    return dict(
        arm=VERSION,
        stage=selected[0].stage,
        windows=len(selected),
        first_seed=selected[0].seed,
        last_seed=selected[-1].seed,
        mean_rows=counts["rows"] / counts["tables"],
        mean_width=counts["features"] / counts["tables"],
        median_rows=sizes.median(heights),
        **counts,
        equal=counts["tables"] // 200 * 13 if selected[0].stage == "A" else 0,
        all_chains_fit_pages=fits,
        inventory_sha256=digest.hexdigest(),
    )


def forecast(stage, baseline, *, jobs, exit_s):
    """Translate observed stage throughput to the proposed inventory.

    One exit review per stage. Estimate all other overhead per successful
    invocation. This timing scenario holds configuration and throughput
    constant. A different review frequency needs its own overhead model.
    """
    s = stage["stage"]
    h = baseline
    n = stage["tables"]
    if not (
        s in plan.TARGET
        and s == h["stage"]
        and jobs > 0
        and stage["windows"] > 0
        and n > 0
        and h["tables"] > 0
        and 0 < h["active_s"] <= h["worker_s"] - exit_s < math.inf
        and exit_s > 0
        and 0 < h["flops"] <= h["active_s"] * demand.PEAK
        and 0 < stage["medium_flops"] < math.inf
        and 0 < stage["paper_flops"] < math.inf
        and 0 < h["capacity_tps"] < math.inf
    ):
        raise ValueError("invalid measured baseline")
    model = h["active_s"] * stage["medium_flops"] / h["flops"]
    supply = n / h["capacity_tps"]
    active = max(model, supply)
    other = (h["worker_s"] - h["active_s"] - exit_s) / jobs
    pilot = int(s == "A" and n == COUNTS[0])
    calls = pilot + math.ceil((stage["windows"] - pilot) / (2 if s == "C" else 3))
    total = active + exit_s + calls * other
    price = float(budget.rate(64))
    paper = price * stage["paper_flops"] / demand.PEAK
    return dict(
        stage=s,
        tables=n,
        calls=calls,
        active_s=active,
        worker_s=total,
        scaled_work_s=model,
        supply_s=supply,
        review_s=exit_s,
        overhead_per_call_s=other,
        active_usd=price * active,
        worker_usd=price * total,
        table_scaled_active_usd=price * h["active_s"] * n / h["tables"],
        paper_at_30_usd=paper / 0.30,
        paper_at_50_usd=paper / 0.50,
    )


def estimate(stage, timings, attempts, reviews):
    """Match successful worker time with this stage's one synchronous exit."""
    name = stage["stage"]
    observed = [r for r in timings if r["stage"] == name]
    if len(observed) != 1:
        raise ValueError("missing or duplicate timing")
    final = [
        float(r["seconds"])
        for r in reviews
        if r["stage"] == r["scope"] == name and int(r["stage_updates"]) > 0
    ]
    if len(final) != 1:
        raise ValueError("missing or duplicate exit")
    calls = sum(r["stage"] == name and int(r["exit_code"]) == 0 for r in attempts)
    target = dict(
        stage=name,
        **{k: int(stage[k]) for k in ("tables", "windows", "medium_flops", "paper_flops")},
    )
    data = dict(
        stage=name,
        **{
            k: float(observed[0][k])
            for k in ("tables", "flops", "active_s", "worker_s", "capacity_tps")
        },
    )
    return forecast(target, data, jobs=calls, exit_s=final[0])


def price(directory, inventory, scale):
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary["curve"] != "COMPLETE" or summary["tables"] != 1_000_000:
        raise ValueError("requires complete rehearsal")

    def table(name):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != summary["files"][name]:
            raise ValueError("changed rehearsal evidence")
        return list(csv.DictReader(io.StringIO(raw.decode())))

    with inventory.open() as stream:
        proposed = list(csv.DictReader(stream))
    if [(r["stage"], int(r["tables"])) for r in proposed] != [
        (s, n * scale) for s, n in zip("ABC", COUNTS, strict=True)
    ] or any(r["arm"] != VERSION or r["all_chains_fit_pages"] != "True" for r in proposed):
        raise ValueError("invalid candidate allocation or staging capacity")
    records = [table(k + ".csv") for k in ("timings", "attempts", "reviews")]
    return [estimate(row, *records) for row in proposed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, required=True, choices=(1, 50))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple("ABC"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.baseline or args.inventory:
        if not (args.baseline and args.inventory) or args.stage:
            parser.error("pricing needs both --baseline and --inventory for all stages")
        rows = price(args.baseline, args.inventory, args.scale)
        with args.out.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return

    def progress(w, n):
        if w.index % 100 == 0:
            print(f"scope={w.stage} window={w.index} counted={n}", flush=True)

    with args.out.open("x", newline="") as stream:
        writer = None
        for stage in args.stage or "ABC":
            row = summarize([w for w in windows(args.scale) if w.stage == stage], emit=progress)
            if not writer:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()

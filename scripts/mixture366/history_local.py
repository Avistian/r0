"""Add History to the cached 25-table feature comparison after all selection is locked."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirm import digest
from dense import inventory
from effective import write_csv
from extra_real import compare
from history_compare import PAIRED
from joint_validation import checked
from local_extension import inputs
from local_panel import cohorts
from local_recount import direct
from matched_widths import read
from paired_breadth import decisions
from paired_report import csv_rows
from report import TASKS


def measure(job):
    o, w, j, tables = job
    offsets, panels, *parts = inventory(o, w, j)
    path = o / f"history{j}/primary-delivery.csv"
    pinned = next(r for r in csv_rows(PAIRED / "history/ledgers.csv") if int(r["block"]) == j)
    if digest(path) != pinned["ledger"]:
        raise ValueError("changed History ledger")
    rows = decisions([r for part in parts for r in part], csv_rows(path))
    chosen = sorted((r for r in rows if r["delivered"]), key=lambda r: r["address"])
    controls = decisions(
        checked(o / f"bank{j}", w, j)[2]["breadth"],
        csv_rows(o / f"history{j}/control-delivery.csv"),
    )
    best = sorted((r for r in controls if r["delivered"]), key=lambda r: r["address"])
    records = []
    for seed, (anchor, baseline) in zip(offsets, panels, strict=True):
        original = read(o / f"history{j}/{seed}-real20.json")
        pools = dict(anchor=anchor, baseline=baseline, best=best, primary=chosen)
        for t in TASKS:
            result = compare(pools, t, tables[t])
            independent = direct(pools, t, tables[t])
            for i, k in enumerate(tables[t]):
                if any(
                    result["by_table"][k]["hits"][p] != values[i]
                    for p, values in independent.items()
                ):
                    raise ValueError("dense recount disagrees")
            for name, group in cohorts(t, original[t], result["by_table"]).items():
                records.append(
                    dict(
                        block=j,
                        seed=seed,
                        task=t,
                        group=name,
                        matched=result["matched"],
                        n=len(group),
                        native=sum(r["hits"]["baseline"] for r in group.values()),
                        history=sum(r["hits"]["primary"] for r in group.values()),
                    )
                )
    return records


def run(args):
    tables = inputs(args.sk, args.pl, args.lab)
    args.out.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [
            r
            for group in pool.map(measure, [(args.o, args.w, j, tables) for j in range(48, 64)])
            for r in group
        ]

    def key(r):
        return (int(r["block"]), int(r["seed"]), r["task"], r["group"])

    controls = {key(r): r for r in csv_rows(args.local / "panels.csv")}
    if len(controls) != 224 or set(controls) != {key(r) for r in rows}:
        raise ValueError("incomplete controls")
    for r in rows:
        old = controls[key(r)]
        if any(int(old[k]) != r[k] for k in ("native", "matched", "n")):
            raise ValueError("unmatched control")
        r.update({k: int(old[k]) for k in ("primary", "nine", "control")})
    summary = []
    for t, g in sorted({(r["task"], r["group"]) for r in rows}):
        rr = [r for r in rows if r["task"] == t and r["group"] == g]
        summary.append(
            dict(
                task=t,
                group=g,
                tables=rr[0]["n"],
                **{
                    k: mean(r[k] for r in rr) / 100
                    for k in ("primary", "nine", "history", "native", "control")
                },
            )
        )
    write_csv(args.out / "local-summary.csv", summary)
    for t in TASKS:
        write_csv(args.out / f"local-{t}.csv", [r for r in rows if r["task"] == t])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("o", "w", "sk", "pl", "lab", "local", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())

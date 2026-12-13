"""Recount all catalog memberships for frozen challengers from retained delivery IDs."""

import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

from balance_profiles import hits
from confirm import digest
from effective import write_csv
from joint_validation import checked
from open_challengers import BLOCKS, policies
from open_report import PAIRED, csv_rows, read
from paired_catalog import reconcile
from report import TASKS


def recount(job):
    o, w, d, j, targets = job
    folder = d / str(j)
    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    chosen, _ = policies(raw, w)
    totals = {key: Counter() for key in targets}
    for name, rows in chosen.items():
        book = csv_rows(folder / f"{name}-delivery.csv")
        if sorted(r["identity"] for r in book if r["delivered"] == "1") != sorted(
            r["identity"] for r in rows
        ):
            raise ValueError("unmatched delivery IDs")
    for seed, (_, baseline) in zip(offsets, panels, strict=True):
        expected = read(folder / f"{seed}-refined.json")
        for t in TASKS:
            n = sum(r["accepted"] and r["task"] == t for r in baseline)
            for name, rows in chosen.items():
                pool = [r for r in rows if r["accepted"] and r["task"] == t]
                counts = reconcile(targets, hits(pool, min(n, len(pool))), t, expected[name])
                for key, count in counts.items():
                    totals[key][name] += count
    print(j, flush=True)
    return totals


def run(o, w, d, out):
    references = {}
    targets = {}
    for path in sorted((PAIRED / "catalog").glob("*.csv")):
        group, task, _ = path.stem.split("-")
        for row in csv_rows(path):
            key = (group, task, row["dataset"])
            references[key] = row
            targets[key] = (
                3 if group == "TabArena" else 2,
                (int(row["band"]), int(row["criterion"])),
            )
    if len(targets) != 762:
        raise ValueError("wrong catalog")
    totals = {key: Counter() for key in targets}
    for j in BLOCKS:
        folder = d / str(j)
        if read(folder / "hashes.json") != {
            p.name: digest(p) for p in folder.iterdir() if p.name != "hashes.json"
        }:
            raise ValueError("changed block evidence")
    with get_context("fork").Pool(3) as pool:
        for result in pool.imap(recount, [(o, w, d, j, targets) for j in BLOCKS]):
            for key, counts in result.items():
                totals[key].update(counts)
    out.mkdir()
    for group, task in sorted({key[:2] for key in targets}):
        rows = []
        for key, row in references.items():
            if key[:2] != (group, task):
                continue
            if totals[key]["mix-6"] != int(row["control"]):
                raise ValueError("published candidate 6 mismatch")
            rows.append(dict({k: v for k, v in row.items() if k != "control"}, **totals[key]))
        for start in range(0, len(rows), 100):
            write_csv(out / f"{group}-{task}-{1 + start // 100}.csv", rows[start : start + 100])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "replay", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.root, args.numeric, args.replay, args.out)

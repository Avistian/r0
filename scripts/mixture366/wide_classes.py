"""Measure dense class strata on the same proposed wide sources, before filtering."""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

from balance_profiles import refine
from confirm import digest
from portfolio import ledger
from robust_report import save
from wide_joint import WIDTHS, jobs
from width_draw import probe


def schedule(rows):
    counts = Counter()
    plan = {}
    for row in sorted(rows, key=lambda r: r["address"]):
        if row["task"] != "classification" or row["active"] <= 64:
            continue
        band = refine(row["active"], (0, 0))[0]
        counts[band] += 1
        if counts[band] <= 18:
            plan[row["address"]] = 2 if counts[band] <= 10 else 3
    return plan


def run(o, j):
    source = o / f"wide{j}"
    path = source / "probe.jsonl"
    if digest(path) != json.loads((source / "receipt.json").read_bytes())["records"]:
        raise ValueError("changed wide sources")
    rows = ledger(path)
    plan = schedule(rows)
    dest = o / f"classes{j}"
    dest.mkdir()
    out = dest / "probe.jsonl"
    with out.open("x") as stream:
        for r, (i, f, k, width) in zip(rows, jobs(j), strict=True):
            if (r["address"], r["family"], r["setting"], r["width"]) != (i, f, k, width):
                raise ValueError("incorrect width schedule")
            if i in plan:
                revised = probe((source, i, f, k), widths=WIDTHS, classes=plan[i])
                if r["sha256"] != revised["sha256"] or r["features"] != revised["features"]:
                    raise ValueError("inputs changed")
                r = dict(revised, operation="curved", requested_classes=plan[i])
            print(json.dumps(r, allow_nan=False), file=stream)
    save(dest / "receipt.json", dict(source=digest(path), records=digest(out), classes=plan))
    print(j, len(plan), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("block", type=int, choices=range(64))
    args = p.parse_args()
    run(args.out, args.block)

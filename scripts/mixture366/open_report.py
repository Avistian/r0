"""Reconcile paired controls, exploratory hits and the frozen replay ledgers."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from allocation_decision import gates
from confirm import digest
from effective import write_csv
from joint_validation import partition
from matched_widths import frontier, metrics, read
from open_challengers import ANCHORS, BLOCKS, recipes
from paired_report import csv_rows
from robust_report import save

PAIRED = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)
FLOORS = {"clf": 0.85, "clf_q10": 0.85, "reg": 0.80, "reg_q10": 0.80}
CATALOG = [
    "OpenML_classification",
    "CC18_classification",
    "BeyondArena_classification",
    "TabArena_classification",
    "OpenML_regression",
    "BeyondArena_regression",
    "TabArena_regression",
]
LOCAL = ["clf_local", "reg_local"]
NAMES = [
    "primary",
    "nine",
    *(f"mix-{i}" for i in range(10)),
    "mix-breadth",
    "quota-behavior",
    "quota-native",
    "useful",
    "support",
    "sparse",
    "incumbent",
]


def missed(row):
    return [k for k, limit in FLOORS.items() if row[k] < limit]


def leaders(rows, fields):
    wins = {}
    for k in fields:
        best = max(r[k] for r in rows)
        wins[k] = sorted(r["name"] for r in rows if r[k] == best)
    return dict(leaders=wins, frontier=sorted(frontier(rows, fields)))


def profile(name, rows):
    values = {}
    for field in rows[0]:
        if field in ("seed", "block"):
            continue
        reducer = min if field in FLOORS else mean
        values[field] = round(reducer(r[field] for r in rows), 7)
    return dict(
        name=name, panels=len(rows), coverage_passes=sum(not missed(r) for r in rows), **values
    )


def quality(name, stats, rows, native):
    checks = {
        "budget": all(x["counts"]["attempts"] == 1200 for x in stats),
        "shares": all(x["shares"] == [504, 96, 408] for x in stats),
        "wide": all(x["wide"] > 0 for x in stats),
        "narrow": all(x["narrow"] > 0 for x in stats),
        "masked": all(x["masked"] > 0 for x in stats),
        "speed": all(x["native_median_s"] <= 0.75 for x in stats),
        "et": all(x["et"] >= 0.90 for x in stats),
        "weak": all(x["weak"] <= 0.03 for x in stats),
    }
    checks.update({k: all(r[k] >= v for r in rows) for k, v in FLOORS.items()})
    for k in (
        "california",
        "house",
        "clf_local",
        "reg_local",
        "CC18_classification",
    ):
        gap = mean(r[k] - b[k] for r, b in zip(rows, native, strict=True))
        checks[k] = gap >= 0 if k in ("california", "house", "reg_local") else gap > 0
    checks["arena"] = (
        mean(
            sum(r[k] - b[k] for k in ("TabArena_classification", "TabArena_regression"))
            for r, b in zip(rows, native, strict=True)
        )
        > 0
    )
    return dict(
        name=name,
        proposals=stats[0]["counts"]["attempts"],
        delivered=sum(x["counts"]["delivered"] for x in stats),
        min_et=min(x["et"] for x in stats),
        max_weak=max(x["weak"] for x in stats),
        max_median_s=max(x["native_median_s"] for x in stats),
        min_native=min(x["shares"][0] for x in stats),
        min_augmented=min(x["shares"][1] for x in stats),
        min_wide=min(x["wide"] for x in stats),
        min_narrow=min(x["narrow"] for x in stats),
        min_masked=min(x["masked"] for x in stats),
        hard=sum(x["hard"] for x in stats),
        useful=sum(x["useful"] for x in stats),
        failed=" ".join(k for k, v in checks.items() if not v),
    )


def verify(path, counts, budget, seen):
    rows = csv_rows(path)
    ids = {r["identity"] for r in rows if r["delivered"] == "1"}
    if (
        len(rows) != budget
        or len({r["address"] for r in rows}) != budget
        or len({r["identity"] for r in rows}) != budget
        or len(ids) != 1008
        or len(ids) != counts["delivered"]
        or sum(r["accepted"] == "1" for r in rows) != counts["accepted"]
        or ids & seen
        or any(
            r["accepted"] not in ("0", "1")
            or r["delivered"] not in ("0", "1")
            or r["delivered"] > r["accepted"]
            for r in rows
        )
    ):
        raise ValueError(f"unmatched ledger {path}")
    seen.update(ids)


def run(root, w, out):
    config = recipes(w)
    if read(root / "recipes.json") != config:
        raise ValueError("unmatched policies")
    stats = defaultdict(list)
    panels = defaultdict(list)
    seen = defaultdict(set)
    receipts = {}
    for j in BLOCKS:
        d = root / str(j)
        hashes = read(d / "hashes.json")
        if hashes != {p.name: digest(p) for p in d.iterdir() if p.name != "hashes.json"}:
            raise ValueError("changed block evidence")
        receipts[j] = digest(d / "hashes.json")
        book = read(d / "stats.json")
        if set(book) != set(NAMES):
            raise ValueError("missing challenger")
        reports = []
        for seed in partition(j)[1]:
            report, real, meta = [
                read(d / f"{seed}{suffix}.json") for suffix in ("", "-real20", "-refined")
            ]
            reports.append(report)
            for name in [*NAMES, "native"]:
                panels[name].append(dict(block=j, seed=seed, **metrics(report, real, meta, name)))
        for name in NAMES:
            s = book[name]
            paired = name in ("primary", "nine")
            budget = 1200 if paired else 2400
            verify(d / f"{name}-delivery.csv", s["counts"], budget, seen[name])
            checks = gates([s["counts"]], [r[name] for r in reports], budget=budget, shifted=paired)
            if any(s[k] != v for k, v in checks.items()):
                raise ValueError("changed quality totals")
            stats[name].append(s)
    summary = [profile(k, rows) for k, rows in panels.items()]
    expected = {r["name"]: r for r in csv_rows(PAIRED / "summary.csv")}
    for r in summary:
        if r["name"] in ANCHORS:
            ref = expected[ANCHORS[r["name"]]]
            if any(float(ref[k]) != v for k, v in r.items() if k != "name"):
                raise ValueError("published anchor changed")
    out.mkdir()
    save(out / "recipes.json", config)
    save(out / "receipts.json", receipts)
    write_csv(out / "summary.csv", summary)
    write_csv(
        out / "checks.csv", [quality(k, v, panels[k], panels["native"]) for k, v in stats.items()]
    )
    save(
        out / "leaders.json",
        {
            label: leaders(summary, keys)
            for label, keys in (
                ("catalog", CATALOG),
                ("local", LOCAL),
                ("all", CATALOG + LOCAL),
                ("synthetic", list(FLOORS)),
            )
        },
    )
    write_csv(
        out / "misses.csv",
        [
            dict(
                name=k,
                block=r["block"],
                seed=r["seed"],
                failed=" ".join(missed(r)),
                **{f: r[f] for f in FLOORS},
            )
            for k, rows in panels.items()
            for r in rows
            if missed(r)
        ],
    )
    for start in (48, 56):
        write_csv(
            out / f"ledgers-{start}.csv",
            [
                dict(name=name, block=j, sha256=digest(root / str(j) / f"{name}-delivery.csv"))
                for j in range(start, start + 8)
                for name in NAMES
            ],
        )
    per = out / "panels"
    per.mkdir()
    for name in NAMES:
        if name not in ANCHORS:
            write_csv(per / f"{name}.csv", panels[name])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.root, args.numeric, args.out)

"""Measure diversity on fixed inventories without feeding audit scores back into selection."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from behavior import PROBES
from breadth_audit import FRESH, TASKS, build, load_test
from confirm import digest
from robust_report import save
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import hypergeom

RESERVED = (
    ("periodic", "regression", 32),
    ("soft-routing", "regression", 8),
    ("partition", "classification", 16),
    ("quadratic", "classification", 64),
)
STAGES = ("proposed", "accepted", "delivered")


def partition(row):
    cell = (row["family"], row["task"], row["width"])
    return "reserved" if cell in RESERVED else "fit"


def validate(rows):
    for field in ("address", "identity", "sha256"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"duplicate {field}")
    if any(r["delivered"] and not r["accepted"] for r in rows):
        raise ValueError("rejected row in delivery")


def clusters(x, radius):
    if len(x) == 1:
        return np.ones(1, dtype=int)
    return fcluster(linkage(x, method="complete", metric="chebyshev"), radius, criterion="distance")


def distribution(keys, sizes):
    counts = np.array(sorted(Counter(keys).values(), reverse=True))
    n = int(counts.sum())
    p = counts / n
    curve = {str(k): round(float(hypergeom.sf(0, n, counts, k).sum()), 5) for k in sizes if k <= n}
    return dict(
        cells=len(p),
        entropy=round(float(np.exp(-p @ np.log(p))), 5),
        collision=round(float(1 / (p @ p)), 5),
        largest=round(float(p[0]), 6),
        top10=round(float(p[:10].sum()), 6),
        curve=curve,
    )


def structure(r):
    f = r["features"]
    return (
        r["family"],
        r["task"],
        r["width"],
        r["operation"],
        int(f["missing"] > 0),
        min(2, int(3 * f["categorical"])),
        min(3, int(4 * f["rank"])),
        int(np.searchsorted([4, 8, 16, 32, 64], f["width"])),
        r["classes"],
    )


def report(rows):
    # Fit clusters separately within task type. Width and family do not constrain similarity.
    rows = sorted(rows, key=lambda r: r["address"])
    sizes = sorted({100, 250, 500, 1000, 1008, len(rows)})
    labels = {}
    by_id = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        values = np.clip([[r["scores"][k] for k in PROBES] for r in group], -1, 1)
        for radius in (0.025, 0.05, 0.1):
            ids = clusters(values, radius)
            labels.setdefault(str(radius), []).extend((task, i) for i in ids)
            if radius == 0.05:
                for r, i in zip(group, ids, strict=True):
                    by_id.setdefault((task, int(i)), []).append(r)
    largest = sorted(by_id.values(), key=len, reverse=True)
    mixed = [g for g in largest if len({r["family"] for r in g}) > 1]
    pair = []
    if mixed:
        a = mixed[0][0]
        b = next(r for r in mixed[0] if r["family"] != a["family"])
        pair = [a["address"], b["address"]]
    return dict(
        n=len(rows),
        structure=distribution([structure(r) for r in rows], sizes),
        behavior={k: distribution(v, sizes) for k, v in labels.items()},
        mixed_clusters=len(mixed),
        members_in_mixed=sum(map(len, mixed)),
        pair=pair,
        singletons=sum(len(g) == 1 for g in largest),
        largest=largest[0][0]["address"],
    )


def write_csv(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def review(folder, name, rows):
    validate(rows)
    rows = sorted(rows, key=lambda r: r["address"])
    stages = dict(
        proposed=rows,
        accepted=[r for r in rows if r["accepted"]],
        delivered=[r for r in rows if r["delivered"]],
    )
    stats = {k: report(group) for k, group in stages.items()}
    for r in rows:
        if bool(r["accepted"]) != (r["reason"] == "accepted"):
            raise ValueError("inconsistent decision")
    cards = {a for p in stats.values() for a in [p["largest"], *p["pair"]]}
    for pred in (
        lambda r: not r["accepted"],
        lambda r: partition(r) == "reserved" and r["delivered"],
    ):
        cards.update([r["address"] for r in rows if pred(r)][:1])
    save(folder / f"{name}-cards.json", [r for r in rows if r["address"] in cards])
    split = [
        dict(
            address=r["address"],
            source=r["sha256"],
            identity=r["identity"],
            family=r["family"],
            task=r["task"],
            width=r["width"],
            split=partition(r),
            accepted=int(r["accepted"]),
            delivered=int(r["delivered"]),
        )
        for r in rows
    ]
    write_csv(folder / f"{name}-split.csv", split)

    def cost(r):
        return r["seconds"] + r["postprocess_s"]

    total = sum(map(cost, rows))
    mass = []
    for family, task, width in sorted({(r["family"], r["task"], r["width"]) for r in rows}):
        group = [r for r in rows if (r["family"], r["task"], r["width"]) == (family, task, width)]
        counts = [len(group), sum(r["accepted"] for r in group), sum(r["delivered"] for r in group)]
        mass.append(
            dict(
                family=family,
                task=task,
                width=width,
                split=partition(group[0]),
                **dict(zip(STAGES, counts, strict=True)),
                **{
                    k + "_share": round(c / len(stages[k]), 7)
                    for k, c in zip(STAGES, counts, strict=True)
                },
                time_share=round(sum(map(cost, group)) / total, 7),
                low_signal=sum(
                    r["scores"]["gbdt"] < (0.02 if task == TASKS[0] else 0.15) for r in group
                ),
                near_perfect=sum(r["scores"]["gbdt"] > 0.98 for r in group),
            )
        )
    write_csv(folder / f"{name}-mass.csv", mass)
    for k in STAGES:
        if sum(r[k] for r in mass) != len(stages[k]):
            raise ValueError("mass mismatch")
        stats[k]["reserved"] = sum(r[k] for r in mass if r["split"] == "reserved")
    save(folder / f"{name}.json", stats)
    return stats


def audit(root, out):
    freeze = root / "frozen.json"
    plans = json.loads(freeze.read_bytes())["plans"]
    out.mkdir()
    manifest = dict(frozen=digest(freeze), reserved=RESERVED, files={})
    sources = {}
    for pair in FRESH:
        _, raw = load_test(root, pair, plans)
        folder = out / str(pair[0])
        folder.mkdir()
        for name, plan in plans.items():
            _, rows = build(raw[name], plan)
            for r in rows:
                key = r["sha256"]
                if sources.setdefault(key, partition(r)) != partition(r):
                    raise ValueError("source crosses partitions")
            stats = review(folder, name, rows)
            print(pair, name, stats["delivered"]["behavior"]["0.05"], flush=True)
        for file in folder.iterdir():
            manifest["files"][str(file.relative_to(out))] = digest(file)
    save(out / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.root, args.out)

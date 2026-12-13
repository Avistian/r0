"""Replay frozen exploratory policies on the 16 paired extension inventories."""

import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import median

from allocation import FAMILIES, allocations
from allocation_audit import selection, statistics
from allocation_decision import gates
from balance_audit import FREEZE
from balance_verify import choose
from breadth_audit import TASKS, build, evidence, inputs
from confirm import digest
from core_share import role
from direct_coverage import selection as paired_selection
from effective import validate
from extra_real import compare
from joint_real import expanded
from joint_validation import checked
from numeric_validation import packet, select
from robust_report import metrics, save
from shape_decision import read
from wide_score import refined

BLOCKS = range(48, 64)
ANCHORS = {"mix-6": "control", "primary": "primary", "nine": "nine", "native": "native"}


def delivery(pool, chosen):
    ids = {r["identity"] for r in chosen}
    records = [dict(z, delivered=z["identity"] in ids) for z in pool]
    validate(records)
    if (
        len(records) != 2400
        or len(ids) != 1008
        or len(chosen) != 1008
        or sum(r["delivered"] for r in records) != 1008
        or Counter(r["task"] for r in chosen) != dict(classification=672, regression=336)
    ):
        raise ValueError("unmatched delivery")
    return records


def recipes(w):
    frozen = packet(w)
    plans = read(FREEZE)["core"]
    settings = read(FREEZE.parent.parent / "effective/choices.json")["choices"]
    if frozen["core"] != plans["margin"]:
        raise ValueError("margin changed")
    return dict(
        numeric=frozen["weights"],
        plans=frozen["plans"],
        quotas=plans,
        choices=settings,
        regression_counts={
            name: dict(zip(FAMILIES, allocations()[q].tolist(), strict=True))
            for name, (*_, q) in settings.items()
        },
    )


def policies(raw, w):
    recipe = recipes(w)
    regular = raw["breadth"]
    chosen = select(regular, packet(w))
    for k in ("native", "behavior"):
        chosen["quota-" + k] = choose(regular, recipe["quotas"][k])
    pools = dict.fromkeys(chosen, regular)
    pools["incumbent"] = raw["incumbent"]
    chosen["incumbent"] = build(raw["incumbent"], recipe["plans"]["incumbent"])[0]
    clf = [r for r in chosen["mix-breadth"] if r["task"] == TASKS[0]]
    for name, (shape, noise, k, q) in recipe["choices"].items():
        pool = raw[f"r{shape}_{noise}"]
        reg = [r for r in pool if r["task"] == TASKS[1]]
        pools[name] = sorted(
            [r for r in regular if r["task"] == TASKS[0]] + reg, key=lambda r: r["address"]
        )
        chosen[name] = sorted(clf + selection(reg, k, q), key=lambda r: r["address"])
    return chosen, pools


def audit(job):
    args, j, local, tables = job
    paired = args.root / f"paired{j}"
    dest = args.out / str(j)
    dest.mkdir()
    offsets, panels, raw = checked(args.root / f"bank{j}", args.numeric, j)
    chosen, pools = policies(raw, args.numeric)
    stats = {}
    for name, rows in chosen.items():
        records = delivery(pools[name], rows)
        stats[name] = dict(
            counts=evidence(dest, name, records, rows)["counts"],
            shares=[sum(role(r) == i for r in rows) for i in range(3)],
            native_median_s=median(r["seconds"] for r in records),
            wide=sum(r["features"]["width"] > 64 for r in rows),
            narrow=sum(r["features"]["width"] < 5 for r in rows),
            masked=sum(r["features"]["missing"] > 0 for r in rows),
            **statistics(rows),
        )
    if digest(dest / "mix-6-delivery.csv") != digest(paired / "control-delivery.csv"):
        raise ValueError("control changed")
    for name in ("primary", "nine"):
        chosen[name] = paired_selection(args.root, j, paired, name)
        stats[name] = read(paired / "stats.json")[name]
        (dest / f"{name}-delivery.csv").write_bytes((paired / f"{name}-delivery.csv").read_bytes())
    print(j, "selected", flush=True)
    reports = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        panel = dict(native=b, **chosen)
        report = metrics(panel, a)
        meta = {k: refined(v, b, local) for k, v in panel.items()}
        real = {
            t: compare(dict(anchor=a, baseline=b, best=chosen["mix-6"], **chosen), t, tables[t])[
                "by_table"
            ]
            for t in TASKS
        }
        saved = read(paired / f"{seed}.json")
        scores = read(paired / f"{seed}-refined.json")
        contexts = read(paired / f"{seed}-real20.json")
        for key, alias in ANCHORS.items():
            if (
                any(report[key][field] != saved[alias][field] for field in ("after", "sensitivity"))
                or meta[key] != scores[alias]
            ):
                raise ValueError((j, key, "unmatched anchor"))
            if key == "native":
                key = alias = "baseline"
            if any(
                row["hits"][key] != contexts[t][d]["hits"][alias]
                for t in TASKS
                for d, row in real[t].items()
            ):
                raise ValueError((j, key, "unmatched local coverage"))
        save(dest / f"{seed}.json", report)
        save(dest / f"{seed}-refined.json", meta)
        save(dest / f"{seed}-real20.json", real)
        reports.append(report)
        print(j, seed, "reconciled", flush=True)
    for name in pools:
        stats[name].update(gates([stats[name]["counts"]], [r[name] for r in reports]))
    save(dest / "stats.json", stats)
    save(dest / "hashes.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


def run(args):
    recipe = recipes(args.numeric)
    local = inputs(args)
    tables = expanded(args.cache, args.openml)
    args.out.mkdir()
    path = args.out / "recipes.json"
    save(path, recipe)
    with get_context("fork").Pool(3) as pool:
        for _ in pool.imap_unordered(
            audit,
            [(args, j, local, tables) for j in BLOCKS],
        ):
            pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "numeric", "out", "cache", "openml"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())

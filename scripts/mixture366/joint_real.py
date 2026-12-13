"""Extend the 17-table audit using three cached, label-free feature views."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from confirm import digest
from extra_real import CONTEXT, SEEDS, compare, contexts
from joint_validation import checked
from measure import descriptors
from portfolio import ledger
from report import TASKS
from robust_report import save

EXTRA = {
    "cmc": (1473, 9, "f1954d85d813fb0586cbc27cfe407e40e238ea0b39a3cf5c652694c1f4225d95"),
    "winequality-red": (
        1599,
        11,
        "65fc57ebcf15bf3264b2e00212539a2c0840f1d6abf6ae9e8f018d58030b4b29",
    ),
    "winequality-white": (
        4898,
        11,
        "b8f4937cecb06e57ba75f5b851e1d0376b3d507d1743d5409cd20bd920120f93",
    ),
}


def expanded(cache, openml):
    tables = {task: {} for task in TASKS}
    for t, name, draws in contexts(cache, openml):
        tables[t][name] = draws
    for i, (name, (n, w, sha)) in enumerate(EXTRA.items()):
        path = cache / "l069-source" / name / f"{name}.csv"
        if (
            digest(path) != sha
            or path.read_text().splitlines()[0].strip().split(",")[-1] != "label"
        ):
            raise ValueError("unknown feature schema")
        x = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(w))
        if x.shape != (n, w) or not np.isfinite(x).all():
            raise ValueError("invalid real features")
        tables[TASKS[0]][name] = [
            descriptors(
                x[np.random.default_rng([s, 37204, i]).choice(n, CONTEXT, replace=False)], CONTEXT
            )
            for s in SEEDS
        ]
    if [len(tables[t]) for t in TASKS] != [17, 3]:
        raise ValueError("incorrect table counts")
    return tables


def audit(o, w, j, tables, tag):
    root = o / f"bank{j}"
    offsets, panels, raw = checked(root, w, j)
    folder = (root if tag == "regular" else o / f"{tag}{j}") / "audit"
    data = {r["identity"]: r for rows in raw.values() for r in rows}
    if tag != "regular":
        for r in ledger(folder.parent / "probe.jsonl"):
            data[r["identity"]] = r
    stats = json.loads((folder / "stats.json").read_bytes())
    choices = {}
    for name in stats:
        with (folder / f"{name}-delivery.csv").open() as stream:
            choices[name] = [
                data[r["identity"]] for r in csv.DictReader(stream) if int(r["delivered"])
            ]
        if len(choices[name]) != 1008:
            raise ValueError("incomplete delivery")
    for seed, (a, b) in zip(offsets, panels, strict=True):
        dest = folder / f"{seed}-real20.json"
        if dest.exists():
            continue
        old = json.loads((folder / f"{seed}-open.json").read_bytes())
        result = {}
        for task in TASKS:
            scores = compare(
                dict(anchor=a, baseline=b, best=choices["control"], **choices), task, tables[task]
            )
            for name in choices:
                before = sum(
                    v["hits"][name] for k, v in scores["by_table"].items() if k not in EXTRA
                )
                if abs(before / 100 - old[name]["rows_" + task]) > 1e-8:
                    raise ValueError("changed original score")
            result[task] = scores["by_table"]
        save(dest, result)
        print(tag, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["out", "numeric", "cache", "openml"]:
        p.add_argument(name, type=Path)
    p.add_argument("block", type=int)
    p.add_argument("tag", choices=["regular", "wide"])
    args = p.parse_args()
    audit(args.out, args.numeric, args.block, expanded(args.cache, args.openml), args.tag)

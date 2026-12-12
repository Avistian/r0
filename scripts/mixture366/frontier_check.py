"""Reconcile against earlier scalar audits and independently verify Pareto membership."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from confirm import digest
from frontier_panels import PANELS
from frontier_synthetic import read
from robust_control import SOURCE
from robust_report import save

ALIASES = {
    "incumbent": "visible/00000",
    "none/2212110": "visible/00000",
    "0000000": "visible/00000",
    "both": "difficulty/2222222",
    "intact": "visible/11111",
    "same": "visible/22222",
    "same_combined": "visible/33333",
    "four": "visible/44444",
    "four_combined": "visible/55555",
}


def original(root):
    data = SOURCE.parent / "difficulty"
    profiles = json.loads((data / "profiles.json").read_bytes())["coverage"]
    counts = {}
    for seed in PANELS:
        rows = read(root / f"external-{seed}.csv")
        n = 0

        def match(name, key, expected, rows=rows):
            code = ALIASES.get(name, name)
            if code.isdigit():
                code = "difficulty/" + code
            if rows[code][key] != round(100 * expected):
                raise ValueError(f"{code} {key} {rows[code][key]} vs {expected}")

        for name, group in profiles[str(seed)].items():
            for key, expected in group.items():
                match(name, key.replace("-", "_"), expected)
                n += 1
        folder = data if seed >= 36750 else SOURCE.parent / "robust"
        real = json.loads((folder / f"real-{seed}.json").read_bytes())
        for name, group in real.items():
            for task, scores in group.items():
                match(name, "rows_" + task, scores["mean_hits"]["best"])
                match("native", "rows_" + task, scores["mean_hits"]["baseline"])
                n += 2
        counts[seed] = n
    return counts


def check(root, k):
    folder = root / "frontiers"
    manifest = json.loads((folder / f"manifest-{k}.json").read_bytes())
    for name, sha in manifest["files"].items():
        if digest(root / name) != sha:
            raise ValueError("input changed")
    path = folder / f"leaderboard-{k}.csv"
    if digest(path) != manifest["full"]:
        raise ValueError("leaderboard changed")
    with path.open() as stream:
        table = list(csv.DictReader(stream))
    keys = list(table[0])[7:16]
    for key, ref in manifest["fronts"].items():
        path = folder / f"{key}-{k}.csv"
        if digest(path) != ref["sha256"]:
            raise ValueError("changed frontier")
        with path.open() as stream:
            front = list(csv.DictReader(stream))
        if front != [r for r in table if int(r[key])] or len(front) != ref["count"]:
            raise ValueError("frontier membership mismatch")
        section = key.split("_")[-1]
        fields = [
            s
            for s in keys
            if section == "all"
            or s.endswith("_" + section)
            or (section == "rows" and s.startswith("rows_"))
            or (section == "metadata" and not s.startswith("rows_"))
        ]
        if key.startswith("floor_"):
            fields = ["floor_" + f for f in fields]
        pool = [r for r in table if not key.startswith("passing_") or int(r["passes"]) == k]
        values = np.array([[float(r[f]) for f in fields] for r in pool])
        expect = np.array([bool(int(r[key])) for r in pool])
        dominated = np.zeros(len(pool), dtype=bool)
        if pool:
            for v in np.unique(values[expect], axis=0):
                dominated |= (values <= v).all(axis=1) & (values < v).any(axis=1)
        if not np.array_equal(~dominated, expect):
            raise ValueError("frontier is dominated or incomplete")
    return len(manifest["fronts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--scalar-only", action="store_true")
    args = p.parse_args()
    counts = original(args.root)
    if args.scalar_only:
        print(counts)
    else:
        verified = {k: check(args.root, k) for k in (4, 6)}
        save(args.root / "frontiers/verified.json", dict(scalar=counts, frontiers=verified))

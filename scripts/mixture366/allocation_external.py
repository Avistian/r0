"""Measure four external regression slices for all allocations after ranking."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from allocation import PAIRS, controls, variants
from arena366 import bucket
from breadth_audit import inputs
from confirm import digest
from effective import write_csv
from extra_real import compare
from frontier_external import measure
from open_profiles import cell
from robust_report import save


def check(rows, a, b, local):
    tables, metadata, arena = local
    task = "regression"
    hits = compare(dict(anchor=a, baseline=b, best=rows), task, tables[task])["mean_hits"]["best"]
    n = min(len(rows), sum(r["accepted"] and r["task"] == task for r in b))
    targets = [
        [cell(w, m) for t, _, w, m, _ in metadata[key].values() if t == task]
        for key in ("OpenML", "BeyondArena")
    ]
    arena_targets = [bucket(r["predictors"], 0) for r in arena if r["classes"] == 0]
    totals = []
    for seed in range(366, 466):
        selected = [
            rows[i]["features"] for i in np.random.default_rng(seed).permutation(len(rows))[:n]
        ]
        cells = Counter(cell(f["width"], f["missing"]) for f in selected)
        widths = Counter(bucket(f["width"], 0) for f in selected)
        totals.append(
            [sum(cells[k] >= 5 for k in group) for group in targets]
            + [sum(widths[k] >= 5 for k in arena_targets)]
        )
    return [*np.mean(totals, axis=0), hits]


def run(args):
    folder = args.out
    frozen = json.loads((folder / "ranking.json").read_bytes())
    if digest(folder / "ranking.csv") != frozen["ranking"]:
        raise ValueError("unmatched ranking")
    with (folder / "ranking.csv").open() as stream:
        ranking = list(csv.DictReader(stream))
    local = inputs(args)
    tables, meta, arena = local
    task = "regression"
    inputs_seen = {}
    panels = []
    dest = folder / "external"
    dest.mkdir()
    for pair in PAIRS:
        refs, records = controls(
            args.root / "grid", args.prior, args.difficulty, args.frontier, pair
        )
        pool, keys, index = variants([c for c in records if c[0]["task"] == task])
        if keys != [
            tuple(int(r[k]) for k in ("shape", "noise", "neighbors", "quota")) for r in ranking
        ]:
            raise ValueError("different ranking order")
        for seed, (a, b, _) in zip(pair, refs, strict=True):
            pad = dict(accepted=False, task="padding", classes=0)
            rows = [r for r in b if r["task"] == task]
            ix = np.zeros((len(index) + 1, 400), dtype=np.int32)
            ix[0] = np.arange(1, 401)
            ix[1:, :336] = index + 401
            fields, values = measure(
                task, a, [pad, *rows, *pool], ix, meta, arena, list(tables[task].values())
            )
            values = values[1:] / 100
            for key in [(5, 25, 4, -1), *map(tuple, frozen["choices"].values())]:
                pos = keys.index(key)
                expected = check([pool[i] for i in index[pos]], a, b, local)
                if not np.allclose(values[pos], expected, atol=1e-8, rtol=0):
                    raise ValueError(f"{seed} {key} {expected} {values[pos]}")
            panels.append(values)
            path = dest / f"{seed}.csv"
            with path.open("x") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["shape", "noise", "neighbors", "quota", *fields])
                writer.writerows([*key, *v] for key, v in zip(keys, values, strict=True))
            inputs_seen[path.name] = digest(path)
            print(seed, flush=True)
    total = np.rint(np.sum(panels, axis=0) * 100).astype(int)
    floors = np.rint(np.min(panels, axis=0) * 100).astype(int)
    for i, r in enumerate(ranking):
        r.update({k: round(x / 600, 6) for k, x in zip(fields, total[i], strict=True)})
        r.update({"floor_" + k: x / 100 for k, x in zip(fields, floors[i], strict=True)})
    counts = {}
    for prefix, matrix in (("mean", total), ("floor", floors)):
        for mode, mask in (
            ("all", np.ones(len(ranking), bool)),
            ("eligible", np.array([r["eligible"] == "1" for r in ranking])),
        ):
            field = f"{prefix}_{mode}"
            coords = np.unique(matrix[mask], axis=0)
            frontier = {
                tuple(x)
                for x in coords
                if not ((coords >= x).all(axis=1) & (coords > x).any(axis=1)).any()
            }
            for i, r in enumerate(ranking):
                r[field] = int(mask[i] and tuple(matrix[i]) in frontier)
            counts[field] = sum(r[field] for r in ranking)
    write_csv(dest / "leaderboard.csv", ranking)
    save(
        dest / "manifest.json",
        dict(
            files=inputs_seen,
            ranking=frozen["ranking"],
            leaderboard=digest(dest / "leaderboard.csv"),
            counts=counts,
            scalar_checks=96,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())

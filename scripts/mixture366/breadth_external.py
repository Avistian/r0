"""Audit each task setting against row samples and metadata after synthetic selection."""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from breadth_rank import KEYS, read
from breadth_screen import NEIGHBORS, PAIRS, SIZES, TASKS, controls, matrix, options, order, select
from confirm import digest
from extra_real import contexts
from frontier_external import measure
from open_profiles import metadata
from robust_control import SOURCE


def inventory(rows, neighbors, task):
    ok = [r for r in rows if r["accepted"] and r["task"] == task]
    ranking = order(matrix(ok, False), "relative", neighbors=neighbors)
    for size in SIZES:
        n = size * (2 if task == TASKS[0] else 1) // 3
        if n > len(ok):
            raise ValueError("insufficient inventory")
        yield size, [ok[j] for j in sorted(ranking[:n])]


def run(job):
    args, pair, meta, arena, tables = job
    root = args.root
    freeze = json.loads((root / "frozen.json").read_bytes())
    panels, all_rows = controls(root / "grid", args.prior, args.difficulty, args.frontier, pair)
    for task in reversed(TASKS):
        records = [c for c in all_rows if c[0]["task"] == task]
        variants = {}
        for setting in options(task):
            raw = [select(c, *setting) for c in records]
            for k in NEIGHBORS:
                for size, rows in inventory(raw, k, task):
                    variants[(*setting, k, size)] = rows
        for seed, (a, b, _) in zip(pair, panels, strict=True):
            file = root / "grid" / f"{seed}-{task}.csv"
            if digest(file) != freeze["files"][file.name]:
                raise ValueError("changed scores")
            data = read(file)
            if list(data) != list(variants):
                raise ValueError("unmatched inventory")
            pool = [dict(accepted=False, task="padding", classes=0)]
            refs = {}
            index = np.zeros((len(data) + 1, 1200), dtype=np.int32)
            for i, rows in enumerate([b, *variants.values()]):
                for j, r in enumerate(rows):
                    if id(r) not in refs:
                        refs[id(r)] = len(pool)
                        pool.append(r)
                    index[i, j] = refs[id(r)]
            fields, hits = measure(task, a, pool, index, meta, arena, tables[task])
            path = root / "external" / file.name
            with path.open("x") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow([*KEYS, *fields])
                writer.writerows([*k, *v] for k, v in zip(data, hits[1:], strict=True))
            print(file.name, len(data), flush=True)


def run_all(args):
    desc = SOURCE.parent / "robust/tabarena.csv"
    files = {p.name: digest(p) for p in (desc, *args.paths)}
    if files != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"]:
        raise ValueError("unexpected descriptors")
    with desc.open() as stream:
        arena = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    tables = {t: [] for t in TASKS}
    for task, _, draws in contexts(args.cache, args.openml):
        tables[task].append(draws)
    if list(map(len, tables.values())) != [14, 3]:
        raise ValueError("changed row sample")
    (args.root / "external").mkdir()
    with mp.get_context("fork").Pool(3) as pool:
        pool.map(run, [(args, pair, metadata(args.paths), arena, tables) for pair in PAIRS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run_all(p.parse_args())

"""Reconcile fine width bands and each feature table for every shape challenger."""

import argparse
import csv
from pathlib import Path

import numpy as np
from balance_profiles import bucket, cell, refine
from breadth_audit import TASKS, inputs
from effective import write_csv
from extra_real import SEEDS, compare
from frontier_external import real_bits
from joint_real import EXTRA, expanded
from shape_screen import bank, candidates
from wide_score import refined

KEYS = ("wide", "narrow", "masked", "tail")


def matched(rows):
    cells = []
    buckets = []
    for r in rows:
        w = r["features"]["width"]
        cells.append(refine(w, cell(w, r["features"]["missing"])))
        buckets.append(refine(w, bucket(w, r["classes"])))
    return cells, buckets


def mapping(keys, targets, n):
    code = {v: i for i, v in enumerate(sorted(set(targets)))}
    ids = np.array([code.get(v, len(code)) for v in keys], dtype=np.int32)
    cols = np.array([code[v] for v in targets], dtype=np.int32)
    width = len(code) + 1
    offsets = np.arange(n, dtype=np.int32)[:, None] * width

    def apply(index):
        slots = ids[index] + offsets
        freq = np.bincount(slots.ravel(), minlength=n * width).reshape(n, width)
        return (freq[:, cols] >= 5).astype(int)

    return apply


def counts(keys, index, targets):
    return mapping(keys, targets, len(index))(index)


def score(task, a, b, pool, ids, local):
    tables, metadata, arena = local
    refs = [r for r in a if r["task"] == task and r["accepted"]]
    n = min(ids.shape[1], sum(r["task"] == task and r["accepted"] for r in b))
    size = min(len(refs), n)
    cells, buckets = matched(pool)
    groups = {}
    for name, panel in metadata.items():
        targets = [refine(w, cell(w, m)) for t, _, w, m, _ in panel.values() if t == task]
        if targets:
            groups[name] = mapping(cells, targets, len(ids))
    targets = [
        refine(r["predictors"], bucket(r["predictors"], r["classes"]))
        for r in arena
        if (r["classes"] == 0) == (task == "regression")
    ]
    groups["TabArena"] = mapping(buckets, targets, len(ids))
    hits = {name: np.zeros(len(ids), int) for name in groups}
    # Each mask has 16 bits. Split the 17 classification tables before encoding.
    names = list(tables[task])
    table_hits = np.zeros((len(ids), len(names)), int)
    pieces = []
    for start in range(0, len(names), 16):
        draws = [tables[task][name] for name in names[start : start + 16]]
        pieces.append((start, real_bits(refs, pool, size, draws), np.arange(len(draws))))
    for j, seed in enumerate(SEEDS):
        matched_ids = ids[:, np.random.default_rng(seed).permutation(ids.shape[1])[:n]]
        for name, lookup in groups.items():
            hits[name] += lookup(matched_ids).sum(1)
        for start, bits, shift in pieces:
            mask = np.bitwise_or.reduce(bits[j, matched_ids[:, :size]], axis=1)
            table_hits[:, start : start + len(shift)] += (mask[:, None] >> shift) & 1
    output = {name + "_" + task: values / len(SEEDS) for name, values in hits.items()}
    for k, name in enumerate(names):
        output["feature_" + name] = table_hits[:, k]
    output["local_" + task] = table_hits.sum(1) / len(SEEDS)
    return output


def run(args):
    o, j = args.out, args.block
    root = o / f"cross{j}"
    offsets, panels, base, wide, shape = bank(o, args.numeric, j)
    pool = base + wide + shape
    grid = dict(candidates(base, wide, shape))
    ids = np.load(root / "delivery.npy", allow_pickle=False)
    for selected, indices in zip(grid.values(), ids, strict=True):
        if [pool[i]["identity"] for i in indices] != [r["identity"] for r in selected]:
            raise ValueError("different selected tasks")
    _, meta, arena = inputs(args)
    tables = expanded(args.cache, args.openml)
    local = tables, meta, arena
    for seed, (a, b) in zip(offsets, panels, strict=True):
        rows = [dict(zip(KEYS, key, strict=True)) for key in grid]
        for task in TASKS:
            index = np.array([[i for i in li if pool[i]["task"] == task] for li in ids])
            result = score(task, a, b, pool, index, local)
            with (root / f"{seed}-{task}.csv").open() as stream:
                for i, (key, row, prior) in enumerate(
                    zip(grid, rows, csv.DictReader(stream), strict=True)
                ):
                    if tuple(int(prior[k]) for k in KEYS) != key:
                        raise ValueError("incorrect order")
                    row.update({name: s[i] for name, s in result.items()})
                    before = sum(row["feature_" + t] for t in tables[task] if t not in EXTRA)
                    if abs(before / 100 - float(prior["rows_" + task])) > 1e-8:
                        raise ValueError("original feature audit drift")
                    if any(row[k] > float(prior[k]) + 1e-8 for k in result if k in prior):
                        raise ValueError("refinement increased support")
        for i in [0, len(rows) // 2, len(rows) - 1]:
            chosen = list(grid.values())[i]
            if any(abs(rows[i][k] - v) > 1e-8 for k, v in refined(chosen, b, local).items()):
                raise ValueError("metadata mismatch")
            for task in TASKS:
                reference = compare(dict(anchor=a, baseline=b, best=chosen), task, tables[task])
                if any(
                    rows[i]["feature_" + k] != v["hits"]["best"]
                    for k, v in reference["by_table"].items()
                ):
                    raise ValueError("feature mismatch")
        write_csv(root / f"{seed}-fine.csv", rows)
        print(j, seed, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

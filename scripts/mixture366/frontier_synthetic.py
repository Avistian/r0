"""Fit policies only to synthetic descriptors. Retain all candidates, including failed settings."""

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np
from confirm import digest
from frontier_panels import PANELS, VISIBLE, matrices
from report import TASKS, support
from robust_report import save
from robust_search import masks


def aligned(anchor, pool, index, task):
    a = [r for r in anchor if r["task"] == task and r["accepted"]]
    accepted = np.array([r["task"] == task and r["accepted"] for r in pool])
    counts = accepted[index].sum(axis=1)
    n = min(len(a), counts[0])
    if counts.min() < n:
        raise ValueError("pool changes sample size")
    return (
        a,
        int(n),
        [
            (
                np.flatnonzero(counts == c),
                index[counts == c][accepted[index[counts == c]]].reshape(-1, c),
            )
            for c in np.unique(counts)
        ],
    )


def score(anchor, pool, index, task):
    a, n, groups = aligned(anchor, pool, index, task)
    values = np.zeros((len(index), 20))
    features = [r if "features" in r else a[0] for r in pool]
    for j in range(20):
        bits = masks(a, features, n, 366 + j)
        for ids, rows in groups:
            selected = np.random.default_rng(366 + j).permutation(rows.shape[1])[:n]
            for start in range(0, len(ids), 256):
                part = rows[start : start + 256][:, selected]
                mask = np.bitwise_or.reduce(bits[part], axis=1)
                values[ids[start : start + 256], j] = np.unpackbits(mask, axis=1).sum(axis=1) / n
    return values


def run(job):
    root, prior, out, seed = job
    anchor, names, pool, index = matrices(root, prior, seed)
    x, y = [score(anchor, pool, index, t) for t in TASKS]

    def count(fn):
        return np.array([fn(r) for r in pool], dtype=bool)[index].sum(axis=1)

    n = count(lambda r: r["accepted"])
    clf = count(lambda r: r["task"] == TASKS[0] and "scores" in r)
    et = count(lambda r: r["accepted"] and r["task"] == TASKS[0])
    weak = count(lambda r: r["task"] == TASKS[0] and "scores" in r and r["scores"]["gbdt"] < 0.02)
    narrow = count(lambda r: r["accepted"] and r["features"]["width"] <= 4)
    masked = count(lambda r: r["accepted"] and r["features"]["missing"] > 0)
    for i in [*range(0, len(names), 977), len(names) - 1]:
        scalar = support(
            {k: [pool[j] for j in index[pos]] for k, pos in [("native", 0), ("check", i)]},
            anchor,
            {},
            True,
        )
        if any(
            scalar["check"][t]["coverage"] != round(v[i, 0], 6)
            for t, v in zip(TASKS, (x, y), strict=True)
        ):
            raise ValueError("synthetic score mismatch")
    with (out / f"synthetic-{seed}.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["recipe", "clf", "reg", "qclf", "qreg", "n", "raw", "et", "weak", "narrow", "masked"]
        )
        writer.writerows(
            zip(
                names,
                x[:, 0],
                y[:, 0],
                np.quantile(x, 0.10, axis=1),
                np.quantile(y, 0.10, axis=1),
                n,
                clf,
                et,
                weak,
                narrow,
                masked,
                strict=True,
            )
        )
    print(seed, len(names), flush=True)


def margins(r):
    return min(
        r["clf"] - 0.85,
        r["reg"] - 0.80,
        (r["n"] - 1000) / 1200,
        r["et"] / r["raw"] - 0.9,
        0.03 - r["weak"] / r["raw"],
    )


def read(path):
    with path.open() as f:
        return {
            r["recipe"]: {k: float(v) for k, v in r.items() if k != "recipe"}
            for r in csv.DictReader(f)
        }


def select(out):
    files = [out / f"synthetic-{s}.csv" for s in PANELS]
    data = list(map(read, files))

    def rank(code):
        rows = [d["visible/" + code] for d in data]
        floor = min(margins(r) for r in rows)
        tail = min(min(r["qclf"] - 0.85, r["qreg"] - 0.8) for r in rows)
        breadth = min(min(r["narrow"], r["masked"]) for r in rows)
        return min(floor, 0), min(tail, 0), breadth, floor

    codes = sorted(VISIBLE, key=rank, reverse=True)
    save(
        out / "selection.json",
        dict(
            leader=codes[0],
            reference="00000",
            proposals=len(codes),
            all_primary=sum(rank(c)[0] >= 0 for c in codes),
            all_lower=sum(min(rank(c)[:2]) >= 0 for c in codes),
            top={c: rank(c) for c in codes[:10]},
            hashes={p.name: digest(p) for p in files},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extension", action="store_true")
    args = p.parse_args()
    seeds = PANELS[4:] if args.extension else PANELS
    with mp.get_context("fork").Pool(3) as workers:
        workers.map(run, [(args.root, args.prior, args.out, s) for s in seeds])
    if not args.extension:
        select(args.out)

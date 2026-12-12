"""Preserve all ties on metadata, real-row and combined Pareto frontiers."""

import argparse
import csv
from pathlib import Path

import numpy as np
from confirm import digest
from frontier_panels import PANELS
from frontier_synthetic import margins, read
from robust_report import save


def skyline(values):
    points, inverse = np.unique(values, axis=0, return_inverse=True)
    keep = []
    for i in np.argsort(-points.sum(axis=1), kind="stable"):
        if not keep or not np.any(np.all(points[keep] >= points[i], axis=1)):
            keep.append(i)
    return np.isin(inverse.reshape(-1), keep)


def write(out, fields, rows):
    with out.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def frontier(root, out, seeds, expected=12881):
    panels = [read(root / f"external-{s}.csv") for s in seeds]
    synth = [read(root / f"synthetic-{s}.csv") for s in seeds]
    names = sorted(set.intersection(*(set(p) for p in panels)))
    if any(list(a) != list(b) for a, b in zip(panels, synth, strict=True)):
        raise ValueError("unmatched candidates")
    fields = list(panels[0]["native"])
    if len(fields) != 9 or len(names) != expected:
        raise ValueError("incomplete population")
    totals = np.array([[[int(p[n][k]) for k in fields] for n in names] for p in panels])
    scores = totals.sum(axis=0)
    n = len(seeds) * 100
    types = {
        "metadata": [i for i, k in enumerate(fields) if not k.startswith("rows_")],
        "rows": [i for i, k in enumerate(fields) if k.startswith("rows_")],
        "all": list(range(len(fields))),
    }
    for task in ("classification", "regression"):
        types[task] = [i for i, k in enumerate(fields) if k.endswith("_" + task)]
    passes = np.array([sum(margins(p[name]) >= 0 for p in synth) for name in names])
    views = {}
    winners = {}
    for key, cols in types.items():
        subset = scores[:, cols]
        views[key] = skyline(subset)
        stable = totals.min(axis=0)[:, cols]
        views["floor_" + key] = skyline(stable)
        eligible = passes == len(seeds)
        mask = np.zeros(len(names), dtype=bool)
        if eligible.any():
            mask[eligible] = skyline(subset[eligible])
        views["passing_" + key] = mask
    for j, key in enumerate(fields):
        best = scores[:, j].max()
        ids = np.flatnonzero(scores[:, j] == best)
        example = min(ids, key=lambda i: (-passes[i], names[i]))
        winners[key] = dict(
            mean=best / n, tied=len(ids), example=names[example], passes=int(passes[example])
        )
    metrics = ["min_clf", "min_reg", "min_et", "max_weak", "min_delivered"]
    rows = []
    for i, name in enumerate(names):
        data = [p[name] for p in synth]
        limits = [
            min(r["clf"] for r in data),
            min(r["reg"] for r in data),
            min(r["et"] / r["raw"] for r in data),
            max(r["weak"] / r["raw"] for r in data),
            min(r["n"] for r in data),
        ]
        rows.append(
            [
                name,
                passes[i],
                *limits,
                *np.round(scores[i] / n, 6),
                *np.round(totals[:, i].min(axis=0) / 100, 6),
                *[int(v[i]) for v in views.values()],
            ]
        )
    k = len(seeds)
    headers = ["recipe", "passes", *metrics, *fields, *["floor_" + f for f in fields], *views]
    full = out / f"leaderboard-{k}.csv"
    write(full, headers, rows)
    summary = {}
    for key, mask in views.items():
        subset = [row for row, ok in zip(rows, mask, strict=True) if ok]
        file = out / f"{key}-{k}.csv"
        write(file, headers, subset)
        summary[key] = dict(count=len(subset), sha256=digest(file))
    return dict(
        panels=seeds,
        candidates=len(names),
        all_primary=int(np.sum(passes == k)),
        best=winners,
        fronts=summary,
        full=digest(full),
        files={
            p.name: digest(p)
            for s in seeds
            for p in (root / f"external-{s}.csv", root / f"synthetic-{s}.csv")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    dest = root / "frontiers"
    dest.mkdir()
    for seeds in (PANELS[:4], PANELS):
        save(dest / f"manifest-{len(seeds)}.json", frontier(root, dest, seeds))

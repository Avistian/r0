"""Preserve all ties on the fine and coarse shape frontiers with matched controls."""

import argparse
import csv
from pathlib import Path

import numpy as np
from confirm import digest
from effective import write_csv
from joint_open import flags
from joint_validation import partition
from robust_report import save
from shape_frontiers import KEYS

TASKS = ("classification", "regression")


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    values = {
        tuple(int(r[k]) for k in KEYS): {k: float(v) for k, v in r.items() if k not in KEYS}
        for r in rows
    }
    if not rows or len(values) != len(rows):
        raise ValueError("incomplete or duplicated rows")
    return values


def panel(root, j, seed):
    folder = root / f"cross{j}"
    source = [
        folder / f"{seed}{tag}.csv" for tag in ("", "-fine", "-classification", "-regression")
    ]
    synth, fine, clf, reg = map(read, source)
    if any(synth.keys() != r.keys() for r in (fine, clf, reg)):
        raise ValueError("unmatched keys")
    merged = {}
    for k in synth:
        merged[k] = {
            **synth[k],
            **fine[k],
            **{"coarse_" + name: x for name, x in (clf[k] | reg[k]).items()},
        }
    return merged, {str(p.relative_to(root)): digest(p) for p in source}


def aggregate(panels):
    keys = sorted(set.intersection(*(set(b) for b in panels)))
    if not keys:
        raise ValueError("no common policy")
    names = list(panels[0][keys[0]])
    if any(row.keys() != set(names) for p in panels for row in p.values()):
        raise ValueError("unmatched schema")
    data = np.array([[[p[k][n] for n in names] for k in keys] for p in panels])
    if not np.isfinite(data).all():
        raise ValueError("invalid metric")
    margin = np.min(
        np.stack(
            [
                data[:, :, names.index(t + s)] - floor
                for t, floor in zip(TASKS, (0.85, 0.80), strict=True)
                for s in ("", "_q10")
            ]
        ),
        axis=0,
    )
    passed = margin.min(0) >= 0
    rows = [
        dict(zip(KEYS, key, strict=True), passes=int(count), minimum_margin=float(worst))
        for key, count, worst in zip(keys, (margin >= 0).sum(0), margin.min(0), strict=True)
    ]
    counts = {}
    for method, op in [("mean", np.mean), ("floor", np.min)]:
        scores = op(data, axis=0)
        for row, values in zip(rows, scores, strict=True):
            row.update(
                {
                    method + "_" + name: round(float(v), 8)
                    for name, v in zip(names, values, strict=True)
                }
            )
        for view in ("fine", "coarse"):
            indices = [
                i
                for i, n in enumerate(names)
                if (
                    n.startswith("coarse_")
                    if view == "coarse"
                    else n.startswith(("OpenML_", "BeyondArena_", "CC18_", "TabArena_", "local_"))
                )
            ]
            if len(indices) != 9:
                raise ValueError("wrong frontier dimensionality")
            coords = np.rint(scores[:, indices] * 100 * len(panels)).astype(int)
            for label, mask in [("all", np.ones(len(rows), bool)), ("passing", passed)]:
                tag = f"{method}_{view}_{label}"
                keep = flags(coords, mask)
                counts[tag] = int(keep.sum())
                for row, value in zip(rows, keep, strict=True):
                    row[tag] = int(value)
    return rows, dict(
        frontiers=counts, common=len(keys), passing=int(passed.sum()), panels=len(panels)
    )


def run(o, out, blocks):
    panels = []
    files = {}
    for j in range(blocks):
        for seed in partition(j)[1]:
            scores, sources = panel(o, j, seed)
            panels.append(scores)
            files.update(sources)
    rows, stats = aggregate(panels)
    out.mkdir()
    path = out / "board.csv"
    write_csv(path, rows)
    save(out / "manifest.json", dict(**stats, board=digest(path), files=files))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("blocks", type=int, choices=range(1, 13))
    args = p.parse_args()
    run(args.root, args.out, args.blocks)

"""Reconcile the 75 controls before comparing exact regression delivery counts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from allocation import PAIRS, allocations
from breadth_rank import read
from confirm import digest
from effective import write_csv
from response import FAMILIES
from robust_report import save


def rank(grid, prior, out):
    with (grid / "quotas.csv").open() as stream:
        rows = csv.reader(stream)
        if tuple(next(rows)) != FAMILIES or not np.array_equal(
            np.array(list(rows), dtype=int), allocations()
        ):
            raise ValueError("unmatched family counts")
    data = {}
    for pair in PAIRS:
        for seed in pair:
            base = read(prior / f"{seed}-regression.csv")
            seen = set()
            with (grid / f"{seed}.csv").open() as stream:
                for r in csv.DictReader(stream):
                    key = tuple(int(r[s]) for s in ("shape", "noise", "neighbors", "quota"))
                    if key in seen:
                        raise ValueError("duplicate setting")
                    seen.add(key)
                    if key[-1] == -1:
                        original = base[200, *key[:3], 1008]
                        for x, y in (
                            ("primary", "primary"),
                            ("lower", "q10"),
                            ("behavior", "behavior"),
                        ):
                            if abs(float(r[x]) - original[y]) > 1e-6:
                                raise ValueError("control mismatch")
                    data.setdefault(key, []).append(
                        [
                            float(r[k])
                            for k in ("primary", "lower", "behavior", "pairs", "hard", "useful")
                        ]
                    )
            if len(seen) != 9675 or seen != data.keys():
                raise ValueError("incomplete settings")
    base = np.array(data[5, 25, 4, -1])
    summary = {}
    for key, records in data.items():
        a = np.array(records)
        if not np.isfinite(a).all() or not np.array_equal(a[::2, 3:], a[1::2, 3:]):
            raise ValueError("invalid matched pool")
        summary[key] = dict(
            floor=a[:, :2].min(),
            profile=a[:, 2].min(),
            gain=(a[:, 2] - base[:, 2]).mean(),
            pairs=a[:, 3].mean(),
            worst_pair_ratio=max(a[:, 3] / base[:, 3]),
            hard=a[:, 4].min(),
            useful=a[:, 5].min(),
        )
    eligible = {
        k: v
        for k, v in summary.items()
        if v["floor"] >= 0.8
        and v["gain"] >= 0
        and v["worst_pair_ratio"] < 1
        and v["hard"] >= 1
        and v["useful"] >= base[:, 5].min()
    }
    chosen = dict(
        sparse=min(eligible, key=lambda k: eligible[k]["pairs"]),
        support=max(eligible, key=lambda k: eligible[k]["profile"]),
        useful=max(eligible, key=lambda k: eligible[k]["useful"]),
    )
    rows = [
        dict(shape=k[0], noise=k[1], neighbors=k[2], quota=k[3], eligible=int(k in eligible), **v)
        for k, v in summary.items()
    ]
    write_csv(out / "ranking.csv", rows)
    save(
        out / "ranking.json",
        dict(
            files={p.name: digest(p) for p in sorted(grid.glob("*.csv"))},
            ranking=digest(out / "ranking.csv"),
            eligible=len(eligible),
            choices=chosen,
            results={n: summary[k] for n, k in dict(breadth=(5, 25, 4, -1), **chosen).items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("grid", "prior", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    rank(args.grid, args.prior, args.out)

"""Reconcile per-panel scalar results for every shortlisted density adjustment."""

import argparse
import csv
from pathlib import Path

from balance import source
from balance_audit import OFFSETS, PAIRS
from breadth_audit import TASKS, external, inputs, load_test
from confirm import digest
from numeric_screen import EVERY
from numeric_validation import packet, select
from robust_report import metrics, save


def check(args):
    frozen = packet(args.out)
    local = inputs(args)
    folder = args.out / "screen"
    checked = {}
    for pair in EVERY:
        if pair in PAIRS:
            panels, raw = load_test(
                args.balance / "validation", pair, frozen["plans"], offsets=OFFSETS
            )
            rows = raw["breadth"]
        else:
            panels, rows = source(args, pair)
        inv = select(rows, frozen)
        for seed, (a, b) in zip(pair, panels, strict=True):
            actual = metrics(dict(native=b, **inv), a)
            opened = external(inv, a, b, *local)
            path = folder / f"{seed}.csv"
            with path.open() as stream:
                grid = {
                    tuple(float(r[k]) for k in ("numeric", "middle", "wide")): r
                    for r in csv.DictReader(stream)
                    if r["k"] == "12" and r["policy"] == "margin"
                }
            for j, weights in enumerate([[1, 1, 1], *frozen["weights"]]):
                key = f"mix-{j}"
                result = actual[key]
                row = grid[tuple(weights)]
                for task, prefix in zip(TASKS, ("clf", "reg"), strict=True):
                    for suffix, value in [
                        ("", result["after"][task]["coverage"]),
                        ("10", result["sensitivity"][task]["q10"]),
                        ("_probe", result["sensitivity"][task]["behavior"]),
                    ]:
                        if abs(float(row[prefix + suffix]) - value) > 1e-6:
                            raise ValueError((seed, key, prefix + suffix))
                for field, value in opened[key].items():
                    if not field.startswith("native_rows") and float(row[field]) / 100 != value:
                        raise ValueError((seed, key, field))
            checked[path.name] = digest(path)
            print(seed, flush=True)
    save(
        folder / "review.json",
        dict(
            files=checked,
            board=digest(folder / "leaderboard.csv"),
            freeze=digest(args.out / "frozen.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "prior",
        "difficulty",
        "frontier",
        "breadth",
        "width",
        "balance",
        "out",
        "cache",
        "openml",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    check(p.parse_args())

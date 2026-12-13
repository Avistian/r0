"""Freeze independent task settings at a common delivery size using synthetic evidence."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from breadth_screen import NEIGHBORS, SIZES, TASKS, TEST, options
from confirm import digest
from frontier_panels import PANELS
from robust_control import SOURCE
from robust_report import save

BASE = (200, 0, 0, 12, 1008)
KEYS = ("threshold", "shape", "noise", "neighbors", "size")


def read(path):
    with path.open() as stream:
        return {
            tuple(int(r[k]) for k in KEYS): {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(stream)
        }


def results(folder, task):
    panels = [read(folder / f"{seed}-{task}.csv") for seed in PANELS]
    keys = [(*setting, k, n) for setting, k, n in product(options(task), NEIGHBORS, SIZES)]
    if not all(list(p) == keys for p in panels):
        raise ValueError("incomplete search")
    for seed, rows in zip(PANELS, panels, strict=True):
        reference = json.loads((SOURCE.parent / f"selection/{seed}.json").read_bytes())["selected"]
        for field, value in (
            ("primary", reference["after"][task]["coverage"]),
            ("q10", reference["sensitivity"][task]["q10"]),
            ("behavior", reference["sensitivity"][task]["behavior"]),
        ):
            if abs(rows[BASE][field] - value) > 1e-6:
                raise ValueError(f"{seed} {task} changed {field}")
    out = {}
    for key in keys:
        rows = [p[key] for p in panels]
        floor = min(min(r["primary"], r["q10"]) for r in rows)
        raw_ok = task != TASKS[0] or all(r["accepted"] >= 1440 and r["weak"] <= 48 for r in rows)
        if raw_ok and floor >= (0.85 if task == TASKS[0] else 0.80):
            out[key] = dict(
                floor=floor,
                behavior=min(r["behavior"] for r in rows),
                narrow=min(r["narrow"] for r in rows),
                masked=min(r["masked"] for r in rows),
                delta=min(p[key]["behavior"] - p[BASE]["behavior"] for p in panels),
            )
    return out


def rank(root):
    folder = root / "grid"
    files = json.loads((folder / "screen.json").read_bytes())
    if len(files) != 12 or any(digest(folder / n) != h for n, h in files.items()):
        raise ValueError("changed scores")
    x, y = [results(folder, t) for t in TASKS]

    def objective(pair):
        a, b = pair
        return (
            min(x[a]["delta"], y[b]["delta"]),
            x[a]["delta"] + y[b]["delta"],
            a[-1],
            min(x[a]["floor"] - 0.85, y[b]["floor"] - 0.8),
        )

    pairs = [(a, b) for a, b in product(x, y) if a[-1] == b[-1]]
    broad = [
        (a, b)
        for a, b in pairs
        if min(x[a]["narrow"], y[b]["narrow"], x[a]["masked"], y[b]["masked"]) >= 5
    ]
    best = max(pairs, key=objective)
    picks = dict(
        incumbent=(BASE, BASE),
        behavior=best,
        volume=max(pairs, key=lambda p: (p[0][-1], objective(p))),
    )
    if broad:
        picks["breadth"] = max(broad, key=objective)
    plans = {
        k: dict(classification=a, regression=b, metrics=[x[a], y[b]]) for k, (a, b) in picks.items()
    }
    save(
        root / "frozen.json",
        dict(
            files=files,
            fields=KEYS,
            valid=[len(x), len(y)],
            combinations=len(pairs),
            broad=len(broad),
            plans=plans,
            confirmation=TEST,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    rank(p.parse_args().root)

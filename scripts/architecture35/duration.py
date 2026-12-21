"""Paired change between two checkpoints of each run on the fixed development panel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from mixture367.mixture_validation import relative_skill

from . import evidence, frozen, rank, train

# These tables predate the longer run. The two paper checkpoints use the corrected draw.
HISTORY = {
    "outcomes/errors.csv": "365e7e6b586561622ab809a1c82cf9503c5a553a8592217fc77621563569c759",
    "context-catalog/halfway-errors.csv": (
        "f5c538be37446f4c712dfccb24e81f55fea00c33250d3b43f3937e34714fa175"
    ),
    "context-catalog/repeat-errors.csv": (
        "95fd4b2684634b66c114b24b06927a5e02d029319ef0ef48a7a5f1ede80dea51"
    ),
}


def references(root, rows):
    """The released predictor is fixed. Pair its single error with both r0 seeds."""

    def source(name):
        path = root / name
        if frozen.sha(path) != HISTORY[name]:
            raise ValueError("unmatched historical errors")
        with path.open() as stream:
            records = list(csv.DictReader(stream))
        if any(
            (r["number"], r["task"]) != (x["number"], x["task"])
            for r, x in zip(rows, records, strict=True)
        ):
            raise ValueError("different panel order")
        return records

    old = source("outcomes/errors.csv")
    half = source("context-catalog/halfway-errors.csv")
    end = source("context-catalog/repeat-errors.csv")
    if any(row["simple"] != float(r["constant"]) for row, r in zip(rows, old, strict=True)):
        raise ValueError("different context baseline")

    def skills(records, labels):
        return np.array(
            [
                [
                    relative_skill(float(x[k]), row["simple"])
                    for x, row in zip(records, rows, strict=True)
                ]
                for k in labels
            ]
        )

    return {
        "released": skills(old, ("released", "released")),
        "paper-5000": skills(half, ("search-repeat_a", "search-repeat_b")),
        "paper-10000": skills(end, ("repeat_a", "repeat_b")),
    }


def trace(tasks, changes):
    """Compute each change before averaging, preserving the original pairing."""
    stats = rank.estimate(tasks, changes)
    return {
        k: stats[k]
        for k in (
            "overall",
            "per_seed",
            "by_task",
            "ci95",
            "task_ci95",
            "wins_both",
            "opposite_datasets",
        )
    }


def analyze(root):
    # A failed final check or incomplete public release blocks even the secondary analysis.
    for profile, end in (("small", 5000), ("medium", 10000)):
        scores, _ = evidence.replay(root / profile)
        if set(scores) != {"0", str(end // 2), str(end)}:
            raise ValueError("unexpected training duration")
    rows, small = evidence.read_errors(root / "small/errors-5000.csv")
    historical = references(root.parent / "issue367/tabicl", rows)

    def medium(step):
        current, values = evidence.read_errors(root / f"medium/errors-{step}.csv", profile="medium")
        for a, b in zip(rows, current, strict=True):
            keys = ("number", "task", "simple", *evidence.DIMS, *evidence.ATTRIBUTES)
            if any(a[k] != b[k] for k in keys):
                raise ValueError("mismatched development episode")
        return values

    half, final = medium(5000), medium(10000)
    tasks = [r["task"] for r in rows]
    gains = {a: final[a] - half[a] for a in train.RETAINED}
    reference = {}
    for k, v in historical.items():
        stats = trace(tasks, v)
        reference[k] = {field: stats[field] for field in ("overall", "by_task")}
    return dict(
        halfway_to_end={a: trace(tasks, gains[a]) for a in train.RETAINED},
        change_in_lead={
            a: trace(tasks, gains[a] - gains[rank.CONTROL]) for a in train.RETAINED[1:]
        },
        vs_small_full={a: trace(tasks, final[a] - small[a]) for a in train.RETAINED},
        vs_paper_full={
            a: trace(tasks, final[a] - historical["paper-10000"]) for a in train.RETAINED
        },
        vs_released={a: trace(tasks, final[a] - historical["released"]) for a in train.RETAINED},
        reference=reference,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="fresh path for the public reductions")
    args = parser.parse_args()
    result = analyze(args.root)
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))

"""Audit broad public metadata against frozen mixes without accessing any target values."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
from compare_catalog import scheduled
from confirm import digest
from portfolio import ledger
from report import TASKS
from shortlist import assemble, blocks
from weights import MODES


def metadata(paths):
    panels = {"OpenML": {}, "CC18": {}, "BeyondArena": {}}
    for path in paths:
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                n = int(float(r["num_instances"]))
                w = int(float(r["num_features"]))
                if "did" in r:
                    key = r["did"]
                    group = "OpenML"
                    missing = float(r["num_missing_values"]) / (n * w)
                    w -= 1
                    task = TASKS[int("num_classes" not in r)]
                    if key in panels[group]:
                        raise ValueError("duplicate OpenML ID")
                else:
                    key = r["dataset_name"]
                    group = "BeyondArena"
                    task = TASKS[int(r["problem_type"] == "regression")]
                    missing = float(r["missing_value_fraction"])
                classes = int(float(r.get("num_classes") or 0))
                row = (task, n, w, missing, classes)
                if (
                    n <= 0
                    or w <= 0
                    or not 0 <= missing <= 1
                    or panels[group].setdefault(key, row) != row
                ):
                    raise ValueError("inconsistent descriptor")
                if group == "OpenML" and "cc18" in r["source"]:
                    panels["CC18"][key] = row
    if list(map(len, panels.values())) != [497, 72, 142]:
        raise ValueError("unexpected population")
    return panels


def cell(width, missing):
    return bisect_left([4, 8, 16, 32, 64], width), bisect_left([0, 0.01, 0.05, 0.20], missing)


def frozen(root, folder):
    board = json.loads((folder / "standings.json").read_bytes())
    for name in ("source.jsonl", "argmax.jsonl", "incumbent.jsonl", "baseline.jsonl"):
        if digest(root / name) != board["hashes"][name]:
            raise ValueError("changed evidence")
    base = scheduled(root, "incumbent", folder / "incumbent.json", 10800)
    inputs = blocks({mode: ledger(root / f"{mode}.jsonl") for mode in MODES}, 36650)
    mixes = dict(native=scheduled(root, "baseline", "baseline", 10800), incumbent=base)
    for entry in board["ranking"]:
        name = entry["name"].split("/")[-1]
        if name == "incumbent":
            continue
        file = folder / f"{name}.json"
        if digest(file) != board["hashes"][f"plans/{name}.json"]:
            raise ValueError("changed recipe")
        mixes[name] = assemble(base, inputs, json.loads(file.read_bytes())["weights"])
    return mixes


def review(panels, mixes):
    output = {}
    for task in TASKS:
        pools = {
            name: [
                cell(r["features"]["width"], r["features"]["missing"])
                for r in rows
                if r["accepted"] and r["task"] == task
            ]
            for name, rows in mixes.items()
        }
        n = min(map(len, pools.values()))
        for group, records in panels.items():
            rows = [r for r in records.values() if r[0] == task]
            if not rows:
                continue
            targets = Counter(cell(w, m) for _, _, w, m, _ in rows)
            profiles = {}
            for name, pool in pools.items():
                samples = [
                    Counter(pool[i] for i in np.random.default_rng(seed).permutation(len(pool))[:n])
                    for seed in range(366, 466)
                ]

                def hits(counts, minimum, targets=targets):
                    return sum(v for k, v in targets.items() if counts[k] >= minimum)

                profiles[name] = dict(
                    matched=n,
                    hits=hits(samples[0], 1),
                    supported_by_five=hits(samples[0], 5),
                    mean_hits=np.mean([hits(s, 1) for s in samples]),
                    mean_five=np.mean([hits(s, 5) for s in samples]),
                    distance_tv=np.mean(
                        [
                            sum(
                                abs(s[k] / n - targets[k] / len(rows))
                                for k in s.keys() | targets.keys()
                            )
                            / 2
                            for s in samples
                        ]
                    ),
                )
            output[group + "-" + task] = dict(
                total=len(rows),
                shorter_than_context=sum(r[1] < 614 for r in rows),
                wider_than_64=sum(r[2] > 64 for r in rows),
                missing_over_5pct=sum(r[3] > 0.05 for r in rows),
                over_ten_classes=sum(r[4] > 10 for r in rows),
                unknown_classes=sum(task == TASKS[0] and r[4] == 0 for r in rows),
                eligible_envelope={
                    f"context{context}-width{width}": sum(
                        n > context and w <= width and (task == TASKS[1] or 2 <= c <= 10)
                        for _, n, w, _, c in rows
                    )
                    for context in (614, 128)
                    for width in (64, 256)
                },
                eligible_64_queries={
                    context: sum(
                        n >= context + 64 and w <= 64 and (task == TASKS[1] or 2 <= c <= 10)
                        for _, n, w, _, c in rows
                    )
                    for context in (614, 384, 256, 192, 128)
                },
                cells={f"{i},{j}": v for (i, j), v in sorted(targets.items())},
                profiles=profiles,
            )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "classification", "regression", "arena"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    files = [args.classification, args.regression, args.arena]
    results = review(metadata(files), frozen(args.root, args.folder))
    print(
        json.dumps(
            dict(sha256={p.name: digest(p) for p in files}, panels=results),
            indent=1,
            allow_nan=False,
        )
    )

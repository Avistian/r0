"""Measure non-additive predictive structure after selection, never for admission."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from breadth_confirm import signal, transform
from interactions import probe
from joint_audit import recipes
from joint_validation import BLOCKS, checked
from response import native
from robust_report import save

from r0.modules.generation import TrainingMixture


def sample(rows):
    # The same address gets the same priority in every recipe.
    result = []
    for task, count in [("classification", 128), ("regression", 64)]:
        ready = [r for r in rows if r["accepted"] and r["task"] == task]
        if len(ready) < count:
            raise ValueError("incomplete sample")
        result.extend(
            sorted(ready, key=lambda r: np.random.default_rng([37202, r["address"]]).random())[
                :count
            ]
        )
    return result


def reconstruct(root, r, plan):
    i = r["address"]
    info, x, y = native(root, i)
    if plan:
        f = r["family"]
        quality = signal(x, y) if i % 3 and f == "graph-augmented" else None
        x, y, op = transform(x, y, i, f, r["setting"], plan[r["task"]][:3], quality)
        if op != r["operation"]:
            raise ValueError("unmatched transformation")
    table = TrainingMixture("reference", core="official").observe(i, x, y)
    if info["sha256"] != r["sha256"] or table.identity != r["identity"] or not table.accepted:
        raise ValueError("unmatched probe task")
    return probe(table.x, table.y, table.context, r["task"] == "classification")


def run(o, w, j):
    root = o / f"bank{j}"
    offsets, panels, raw = checked(root, w, j)
    plans = json.loads((root / "frozen.json").read_bytes())["plans"]
    by_id = {r["identity"]: plans[name] for name, rows in raw.items() for r in rows}
    groups = {f"reference-{s}": sample(a) for s, (a, _) in zip(offsets, panels, strict=True)}
    for name, _, chosen in recipes(o, w, j, raw):
        with (root / "audit" / f"{name}-delivery.csv").open() as stream:
            ids = [r["identity"] for r in csv.DictReader(stream) if int(r["delivered"])]
        if ids != [r["identity"] for r in chosen]:
            raise ValueError("unmatched delivery")
        groups[name] = sample(chosen)
    out = root / "interactions"
    out.mkdir(exist_ok=True)
    jobs = {r["identity"]: r for rows in groups.values() for r in rows}
    print(j, len(groups), len(jobs), flush=True)
    cache = {}
    for i, (key, r) in enumerate(jobs.items()):
        file = out / f"{key}.json"
        if not file.exists():
            scores = reconstruct(root, r, by_id.get(key))
            tmp = file.with_suffix(".partial")
            tmp.write_text(json.dumps(scores, allow_nan=False))
            tmp.replace(file)
        cache[key] = json.loads(file.read_bytes())
        if (i + 1) % 100 == 0:
            print(j, i + 1, flush=True)
    data = {
        name: [
            dict(
                identity=r["identity"],
                address=r["address"],
                family=r["family"],
                task=r["task"],
                width=r["features"]["width"],
                **cache[r["identity"]],
            )
            for r in rows
        ]
        for name, rows in groups.items()
    }
    save(out / "samples.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(BLOCKS))
    args = p.parse_args()
    run(args.out, args.numeric, args.block)

"""Measure label scarcity on frozen tasks with a common, untouched query subset."""

import argparse
import json
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np
from extra_real import frozen
from measure import scores
from report import TASKS
from response import draw

from r0.modules.generation import TrainingMixture


def probe(job):
    root, r = job
    i = r["address"]
    if "mode" in r:
        if r["mode"] != "argmax":
            raise ValueError("unexpected target mode")
        with np.load(root / "control" / f"{i:05d}.npz", allow_pickle=False) as data:
            x, y, p = data["x"], data["y"], data["probs"]
            if i % 3 and p.size:
                y = p.argmax(1)
    else:
        _, table = draw(root, i, r["family"], r["setting"])
        if table.identity != r["identity"]:
            raise ValueError("changed observation")
        x, y = table.x, table.y
    output = []
    for n in (614, 384, 256, 192, 128):
        idx = np.r_[0:n, 614:678]
        task = TrainingMixture("reference", rows=n + 64, context=n, core="official")
        observed = task.observe(i, x[idx], y[idx])
        if n == 614 and observed.accepted != r["accepted"]:
            raise ValueError("context decision changed")
        lift = scores(observed.x, observed.y, n, observed.classification)["gbdt"]
        output.append(dict(context=n, accepted=observed.accepted, lift=lift))
    return dict(address=i, task=r["task"], results=output)


def run(root):
    name, sha, panel = frozen(root)
    with mp.get_context("fork").Pool(4) as pool:
        rows = pool.map(probe, [(root, r) for r in panel["best"]], chunksize=4)
    if len({r["address"] for r in rows}) != 1200:
        raise ValueError("unexpected panel")
    totals = {}
    for task in TASKS:
        pairs = [r["results"] for r in rows if r["task"] == task]
        counts = []
        for k in range(len(pairs[0])):
            values = [p[k] for p in pairs]
            counts.append(
                dict(
                    context=values[0]["context"],
                    attempts=len(values),
                    passed=sum(v["accepted"] for v in values),
                    below_002=sum(v["lift"] < 0.02 for v in values),
                    median_lift=float(np.median([v["lift"] for v in values])),
                )
            )
        totals[task] = dict(
            counts=counts,
            lost=sum(a["accepted"] and not b["accepted"] for a, *_, b in pairs),
            gained=sum(b["accepted"] and not a["accepted"] for a, *_, b in pairs),
        )
    with (root / "context-sweep.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=f)
    return dict(leader=name, recipe=sha, query_range=[614, 678], tasks=totals)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root), indent=1))

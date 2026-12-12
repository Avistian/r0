"""Exploratory paired ablation. Reuse unchanged observations and score both crossed arms."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from confirm import digest
from difficulty_audit import verify
from difficulty_draw import DISCOVERY, FRESH, pair
from difficulty_search import compose, load
from response import native
from robust_report import metrics, save
from screen import observation

from r0.modules.generation import TrainingMixture


def cross(job):
    bank, old, both = job
    i = old["address"]
    f = old["family"]
    k = old["setting"]
    if f in ("factor", "graph-augmented"):
        return old, both, "unchanged"
    info, x, y = native(bank, i)
    a, u = pair(x, y, i, f, k, 0)
    b, v = pair(x, y, i, f, k, 2)
    if np.array_equal(a, b, equal_nan=True):
        return old, both, "unchanged"
    if info["sha256"] != old["sha256"] or both["address"] != i:
        raise ValueError("unmatched input")
    plan = TrainingMixture("reference", core="official")
    if (
        plan.observe(i, a, u).identity != old["identity"]
        or plan.observe(i, b, v).identity != both["identity"]
    ):
        raise ValueError("changed endpoints")
    mode = "narrow" if a.shape != b.shape else "masked" if np.isnan(b).any() else "quantized"

    def score(features, target):
        start = time.monotonic()
        t = plan.observe(i, features, target)
        return observation(info.copy(), t, i, f, k, start)

    return score(b, u), score(a, v), mode


def run(root, prior):
    verify(root, prior)
    folder = root / "crossed"
    folder.mkdir()
    with mp.get_context("fork").Pool(8) as pool:
        for seed in (*DISCOVERY, *FRESH):
            bank = root if seed in FRESH else prior / "next" if seed == 36740 else prior
            anchor, baseline, pools = load(root, prior, seed)
            old = compose(pools, "0000000")
            both = compose(pools, "2222222")
            jobs = ((bank, a, b) for a, b in zip(old, both, strict=True))
            file = folder / f"{seed}.jsonl"
            with file.open("x") as stream:
                records = []
                for r in pool.imap(cross, jobs, chunksize=8):
                    print(json.dumps(r, allow_nan=False), file=stream)
                    records.append(r)
            panel = dict(
                native=baseline,
                incumbent=old,
                features=[r[0] for r in records],
                noise=[r[1] for r in records],
                both=both,
            )
            counts = {}
            for key, rows in panel.items():
                if key == "native":
                    continue
                groups = Counter()
                for r, (_, _, mode) in zip(rows, records, strict=True):
                    if r["task"] == "classification":
                        groups[mode, "total"] += 1
                        groups[mode, "weak"] += int(r["scores"]["gbdt"] < 0.02)
                counts[key] = {f"{mode}_{metric}": n for (mode, metric), n in groups.items()}
            save(
                folder / f"{seed}.json",
                dict(sha256=digest(file), groups=counts, metrics=metrics(panel, anchor)),
            )
            print(seed, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    run(args.root, args.prior)

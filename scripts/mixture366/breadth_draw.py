"""Measure context-only native classification signal before choosing a response law."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from measure import mixture_numeric
from response import N, native
from robust_control import SOURCE
from robust_report import save
from screen import observation, schedule
from sklearn.ensemble import ExtraTreesClassifier

from r0.modules.generation import TrainingMixture


def signal(x, y):
    # No query labels or features reach either side of this split.
    train = 410
    z = mixture_numeric(x[:N], train)
    labels = y[:N].astype(int)
    baseline = np.bincount(labels[:train]).argmax()
    errors = int(np.sum(labels[train:] != baseline))
    if not errors:
        return -1.0
    model = ExtraTreesClassifier(n_estimators=16, n_jobs=1, random_state=36831)
    pred = model.fit(z[:train], labels[:train]).predict(z[train:])
    return float(1 - np.sum(pred != labels[train:]) / errors)


def observe(job):
    bank, i, f, k = job
    start = time.monotonic()
    info, x, y = native(bank, i)
    quality = signal(x, y)
    context_s = time.monotonic() - start
    task = TrainingMixture("reference", core="official").observe(i, x, y)
    row = observation(info, task, i, f, k, start)
    return dict(signal=quality, context_s=context_s, row=row)


def generate(out, prior, difficulty):
    folder = out / "context"
    folder.mkdir()
    with mp.get_context("fork").Pool(7) as workers:
        for seed, offset in {**DISCOVERY, **FRESH}.items():
            bank = difficulty if seed in FRESH else prior / "next" if seed == 36740 else prior
            jobs = (
                (bank, i, f, k)
                for i, f, k in schedule(SOURCE / "incumbent.json", offset)
                if i % 3 and f == "graph-augmented"
            )
            path = folder / f"{seed}.jsonl"
            with path.open("x") as stream:
                for r in workers.imap(observe, jobs, chunksize=4):
                    print(json.dumps(r, allow_nan=False), file=stream)
            print(seed, digest(path), flush=True)
    save(folder / "hashes.json", {p.name: digest(p) for p in folder.glob("*.jsonl")})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "difficulty"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    generate(args.out, args.prior, args.difficulty)

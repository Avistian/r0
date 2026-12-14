"""A synthetic-only comparison of response noise and context-fitted feature transforms."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from response import N, native, response
from robust_control import PANELS, SOURCE
from robust_draws import curved, read
from screen import observation, schedule, score

from r0.modules.generation import TrainingMixture

DISCOVERY = {**PANELS, 36740: 43200}
FRESH = {36750: 48048, 36760: 51648}
OLD = json.loads((SOURCE.parent / "robust/best.json").read_bytes())["laws"]


def pair(x, y, i, family, setting, level, *, context=N):
    law = OLD[family]
    if law == "curved":
        y = curved(x, y, i, family, context=context)
    else:
        features, y = response(x, y, i, family, setting, context=context)
        if law == "incumbent":
            x = features
    if not level or (family == "graph-augmented" and i % 3 == 0):
        return x, y
    rng = np.random.default_rng([36751, i])
    # Mix easy and hard episodes, with no attempt to choose individual learnable draws.
    fraction = rng.uniform(0.02, 0.28 if level == 1 else 0.46)
    if i % 3:
        # Draw nominal alternatives from context only. Unselected labels stay unchanged.
        y = np.where(rng.random(len(y)) < fraction, rng.choice(y[:context], size=len(y)), y)
    else:
        y = y + rng.normal(size=len(y)) * np.std(y[:context]) * fraction * 2
    if family == "graph-augmented" or level == 1:
        return x, y
    x = x.astype(float, copy=True)
    # No extra masks on the factor coordinates, which may have authored missingness.
    if family == "factor":
        return x, y
    op = rng.random()
    if op < 0.08:
        width = int(rng.integers(1, min(4, x.shape[1]) + 1))
        x = x[:, rng.choice(x.shape[1], width, replace=False)]
    elif op < 0.22:
        x[rng.random(x.shape) < rng.uniform(0.002, 0.09)] = np.nan
    elif op < 0.32:
        for j in rng.choice(x.shape[1], max(1, x.shape[1] // 6), replace=False):
            cuts = np.quantile(x[:context, j], rng.uniform(0, 1, int(rng.integers(1, 10))))
            x[:, j] = np.searchsorted(np.sort(cuts), x[:, j])
    return x, y


def evaluate(job):
    bank, i, f, k, levels = job
    plan = TrainingMixture("reference", core="official")
    out = {}
    for level in levels:
        start = time.monotonic()
        info, x, y = native(bank, i)
        x, y = pair(x, y, i, f, k, level)
        t = plan.observe(i, x, y)
        out[level] = observation(info, t, i, f, k, start)
    return out


def draw(root, prior, fresh):
    with mp.get_context("fork").Pool(8) as pool:
        for seed, offset in (FRESH if fresh else DISCOVERY).items():
            bank = root if fresh else prior if seed != 36740 else prior / "next"
            folder = root / str(seed)
            folder.mkdir()
            if fresh:
                for name in ("anchor", "baseline"):
                    jobs = ((bank, *j) for j in schedule(name, offset))
                    with (folder / f"{name}.jsonl").open("x") as stream:
                        for r in pool.imap(score, jobs, chunksize=4):
                            print(json.dumps(r, allow_nan=False), file=stream)
            else:
                base = read(bank / str(seed), offset)
            jobs = (
                (bank, i, f, k, range(int(not fresh), 3))
                for i, f, k in schedule(SOURCE / "incumbent.json", offset)
            )
            with (folder / "choices.jsonl").open("x") as stream:
                for variants in pool.imap(evaluate, jobs, chunksize=4):
                    if not fresh:
                        r = variants[1]
                        variants[0] = base[OLD[r["family"]]][r["address"] - offset - 6000]
                    print(json.dumps(variants, allow_nan=False), file=stream)
            print(seed, digest(folder / "choices.jsonl"), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    draw(args.root, args.prior, args.fresh)

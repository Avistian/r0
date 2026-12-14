"""Reconstruct selected response laws and evaluate on disjoint raw banks."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from breadth_draw import signal
from breadth_screen import TASKS, TEST
from confirm import digest
from difficulty_draw import pair
from response import N, native, response
from robust_control import SOURCE
from robust_draws import curved
from robust_report import save
from screen import observation, schedule, score

from r0.modules.generation import TrainingMixture


def transform(x, y, i, f, k, settings, quality, *, context=None):
    # Preserve the #366 replay when no pilot context was supplied.
    check = slice(None, context)
    context = N if context is None else context
    threshold, shape, noise = settings
    if f == "graph-augmented":
        if i % 3 == 0 or quality >= threshold / 100:
            return x, y, "native"
        return x, curved(x, y, i, f, context=context), "curved"
    if f == "factor":
        return x, curved(x, y, i, f, context=context), "curved"
    if shape:
        altered, _ = pair(x, y, i, f, k, 2, context=context)
        if altered.shape != x.shape and shape in (2, 4, 5):
            if shape in (4, 5):
                order = np.random.default_rng([36752, i]).permutation(x.shape[1])
                counts = [len(np.unique(x[:context, j])) for j in order]
                cols = order[np.argsort(-np.array(counts), kind="stable")[:4]]
                altered = x[:, cols]
            return *pair(altered, y, i, f, k, 0, context=context), "narrow"
        if (
            shape in (1, 5)
            and altered.shape == x.shape
            and not np.array_equal(altered[check], x[check], equal_nan=True)
        ):
            _, target = pair(x, y, i, f, k, 0, context=context)
            return altered, target, "masked" if np.isnan(altered[check]).any() else "quantized"
    if np.random.default_rng([36832, i]).random() * 100 < noise:
        return *pair(x, y, i, f, k, 1, context=context), "noisy"
    _, target = response(x, y, i, f, k, context=context)
    return x, target, "unmasked"


def candidate(job):
    bank, i, f, k, plans = job
    start = time.monotonic()
    info, x, y = native(bank, i)
    quality = signal(x, y) if i % 3 and f == "graph-augmented" else None
    prepared = time.monotonic() - start
    task = TASKS[0 if i % 3 else 1]
    result = {}
    cache = {}
    plan = TrainingMixture("reference", core="official")
    for name, p in plans.items():
        settings = tuple(p[task][:3])
        if settings not in cache:
            start = time.monotonic() - prepared
            a, b, op = transform(x, y, i, f, k, settings, quality)
            record = observation(info.copy(), plan.observe(i, a, b), i, f, k, start)
            record.update(operation=op, signal=quality)
            cache[settings] = record
        result[name] = cache[settings]
    return result


def generate(root, seed, *, offsets=TEST):
    freeze = root / "frozen.json"
    plans = json.loads(freeze.read_bytes())["plans"]
    dest = root / str(seed)
    dest.mkdir()
    with mp.get_context("fork").Pool(6) as pool:
        for name in ("anchor", "baseline", "choices"):
            is_mix = name == "choices"
            source = SOURCE / "incumbent.json" if is_mix else name
            jobs = (
                (root, *j, plans) if is_mix else (root, *j) for j in schedule(source, offsets[seed])
            )
            with (dest / f"{name}.jsonl").open("x") as stream:
                for r in pool.imap(candidate if is_mix else score, jobs, chunksize=4):
                    print(json.dumps(r, allow_nan=False), file=stream)
            print(seed, name, flush=True)
    save(
        dest / "receipt.json",
        dict(frozen=digest(freeze), files={p.name: digest(p) for p in dest.glob("*.jsonl")}),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=TEST)
    args = parser.parse_args()
    generate(args.root, args.seed)

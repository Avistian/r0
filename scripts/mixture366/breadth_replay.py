"""Rebuild shortlist input and target digests without reusing the search composition code."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np
from breadth_audit import FRESH, PAIRS, load_dev, load_test
from breadth_confirm import transform
from breadth_draw import signal
from confirm import digest
from difficulty_draw import DISCOVERY
from response import N, native
from robust_report import save

from r0.modules.generation import TrainingMixture


def identity(i, x, y):
    # Independent byte check against the retained official mixture table contract.
    h = hashlib.sha256(TrainingMixture("reference", core="official").identity.encode())
    h.update(str((i, N, (0,) * x.shape[1], bool(i % 3), x.shape)).encode())
    h.update(x.astype(np.float64).tobytes())
    h.update(y.astype(np.int64 if i % 3 else np.float64).tobytes())
    return h.hexdigest()


def replay(job):
    bank, group, plans = job
    r = group["incumbent"]
    i, f, k = r["address"], r["family"], r["setting"]
    info, x, y = native(bank, i)
    quality = signal(x, y) if i % 3 and f == "graph-augmented" else None
    cache = {}
    counts = Counter()
    for name, row in group.items():
        key = tuple(plans[name][r["task"]][:3])
        if key not in cache:
            a, b, op = transform(x, y, i, f, k, key, quality)
            cache[key] = identity(i, a, b), op
        expected, op = cache[key]
        if (row["address"], row["sha256"], row["identity"]) != (i, info["sha256"], expected):
            raise ValueError(f"{i} {name} {op} changed")
        if "operation" in row and (row["operation"], row["signal"]) != (op, quality):
            raise ValueError("changed routing")
        counts[name + "/" + op] += 1
    return counts


def jobs(args, pair, raw, plans):
    for j in range(2400):
        seed = pair[j // 1200]
        if pair in FRESH:
            bank = args.root
        elif seed in DISCOVERY:
            bank = args.prior / "next" if seed == 36740 else args.prior
        else:
            bank = args.difficulty
        yield bank, {name: rows[j] for name, rows in raw.items()}, plans


def run(args):
    freeze = args.root / "frozen.json"
    plans = json.loads(freeze.read_bytes())["plans"]
    with mp.get_context("fork").Pool(3) as pool:
        for pair in FRESH if args.fresh else PAIRS:
            _, raw = (
                load_test(args.root, pair, plans) if args.fresh else load_dev(args, pair, plans)
            )
            counts = Counter()
            for item in pool.imap(replay, jobs(args, pair, raw, plans), chunksize=12):
                counts.update(item)
            if sum(counts.values()) != 2400 * len(plans):
                raise ValueError("incomplete replay")
            save(
                args.root / f"replay-{pair[0]}.json",
                dict(
                    frozen=digest(freeze),
                    addresses=2400,
                    comparisons=sum(counts.values()),
                    routes=counts,
                ),
            )
            print(pair, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "difficulty", "frontier"):
        p.add_argument(k, type=Path)
    p.add_argument("--fresh", action="store_true")
    run(p.parse_args())

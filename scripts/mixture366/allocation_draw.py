"""Generate frozen alternative regression responses on a disjoint upstream bank."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

from allocation import allocations
from breadth_confirm import transform
from confirm import digest
from response import native
from robust_control import SOURCE
from robust_report import save
from screen import observation, schedule

from r0.modules.generation import TrainingMixture


def draw(job):
    bank, i, f, k, settings = job
    start = time.monotonic()
    info, x, y = native(bank, i)
    prepared = time.monotonic() - start
    plan = TrainingMixture("reference", core="official")
    result = {}
    cache = {}
    for name, (shape, noise, _, _) in settings.items():
        key = shape, noise
        if key not in cache:
            start = time.monotonic() - prepared
            a, b, op = transform(x, y, i, f, k, (200, shape, noise), None)
            record = observation(info.copy(), plan.observe(i, a, b), i, f, k, start)
            record.update(operation=op, signal=None)
            cache[key] = record
        result[name] = cache[key]
    return result


def generate(root, out, seed):
    source = root / "frozen.json"
    offset = json.loads(source.read_bytes())["confirmation"][str(seed)]
    freeze = out / "choices.json"
    settings = json.loads(freeze.read_bytes())["choices"]
    path = out / f"{seed}.jsonl"
    jobs = (
        (root / "panels", *j, settings)
        for j in schedule(SOURCE / "incumbent.json", offset)
        if j[0] % 3 == 0
    )
    with path.open("x") as stream, mp.get_context("fork").Pool(3) as pool:
        for record in pool.imap(draw, jobs, chunksize=4):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    save(
        out / f"{seed}.json",
        dict(
            source=digest(source),
            choices=digest(freeze),
            records=digest(path),
            allocations={n: allocations()[s[-1]].tolist() for n, s in settings.items()},
        ),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    generate(args.root, args.out, args.seed)

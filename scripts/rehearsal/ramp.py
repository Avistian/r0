"""Paired offline schedules for increasing both height and width within each stage.

The comparison moves whole proposed optimizer steps. The source window,
specialist, shape, slot addresses and microbatches stay attached to each step.
It has no path to a live training process.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from graph_supply import demand

from . import height, plan

VERSION = "order-only-1"
MIXED = 0.35
HOLD = 0.60
PHASES = ("first_30", "next_30", "last_40")


def midrank(pairs):
    """Table-weighted midpoints of the tied masses, in the original order."""
    hist = Counter()
    for value, count in pairs:
        if type(count) is not int or count < 1:
            raise ValueError("invalid table count")
        hist[value] += count
    total = hist.total()
    seen = 0
    rank = {}
    for value, count in sorted(hist.items()):
        rank[value] = (seen + count / 2) / total
        seen += count
    return [rank[value] for value, _ in pairs]


def order(shapes, *, seed, gradual):
    """Ease into larger shapes, with a broadly mixed stream throughout.

    Give about 35% of blocks an independent time. Order the rest by their
    joint rank with jitter. Randomize the upper 40% of times to stop shifting
    the target as the learning rate approaches its floor.
    """
    rng = random.Random(seed)
    n = midrank([(n, b) for n, _, b in shapes])
    f = midrank([(f, b) for _, f, b in shapes])
    size = midrank(
        [((n[i] + f[i]) / 2 + rng.uniform(-0.15, 0.15), b) for i, (_, _, b) in enumerate(shapes)]
    )
    keys = []
    for value in size:
        u, mix, finish = rng.random(), rng.random(), rng.random()
        when = u if mix < MIXED or not gradual else value
        keys.append(when if when < HOLD else HOLD + (1 - HOLD) * finish)
    return sorted(range(len(keys)), key=keys.__getitem__)


@dataclass(frozen=True)
class Batch:
    index: int
    rows: int
    width: int
    tables: int
    flops: int


def pack(groups, target):
    """Split only at the accumulation threshold or the original window boundary."""
    if type(target) is not int or target < 1:
        raise ValueError("invalid accumulation target")
    count, current = 0, []
    for batch in groups:
        current.append(batch)
        count += batch.tables
        if count >= target:
            yield tuple(current)
            count, current = 0, []
    if current:
        yield tuple(current)


def shape(block):
    tables = sum(g.tables for g in block)
    return (
        sum(g.rows * g.tables for g in block) / tables,
        sum(g.width * g.tables for g in block) / tables,
        tables,
    )


def blocks(windows):
    index = 0
    result = {True: [], False: []}
    digest = hashlib.sha256()
    for case, groups in windows:
        role = case.role
        per_head = {True: [], False: []}
        for g in groups:
            key = bool(role(g.slots[0])[1])
            n, f, b = g.rows, g.width, len(g.slots)
            schedule = case.schedule(g).balanced().options()["schedule"]
            flops = 3 * demand.batch_forward_flops(
                n, f, demand.context_size(n), key, b, schedule, profile=plan.PROFILE
            )
            digest.update(json.dumps([case.seed, case.offset, n, f, g.slots, key]).encode())
            per_head[key].append(Batch(index, n, f, b, flops))
            index += 1
        for key in per_head:
            result[key].extend(pack(per_head[key], plan.TARGET[case.stage]))
    return result, digest.hexdigest()


def paired(stage, population, steps, digest, *, gradual):
    counts = [Counter() for _ in PHASES]
    trace = hashlib.sha256(digest.encode())
    for key, items in steps.items():
        shapes = list(map(shape, items))
        seq = order(shapes, seed=plan.SEED + 2 * "ABC".index(stage) + key, gradual=gradual)
        if sorted(seq) != list(range(len(items))):
            raise ValueError("step lost or duplicated")
        goal = sum(b for _, _, b in shapes)
        seen = 0
        for i in seq:
            count = shapes[i][2]
            fraction = (seen + count / 2) / goal
            phase = counts[int(fraction >= 0.3) + int(fraction >= HOLD)]
            phase["steps"] += 1
            trace.update(json.dumps([key, [g.index for g in items[i]]]).encode())
            for g in items[i]:
                n, f, b = g.rows, g.width, g.tables
                phase.update(
                    tables=b,
                    classification=int(key) * b,
                    rows=n * b,
                    features=f * b,
                    cells=n * f * b,
                    medium_flops=g.flops,
                    short=b * (n <= 1024),
                    narrow=b * (f <= 16),
                    wide=b * (f >= 128),
                    tall_wide=b * (n >= demand.STAGES["ABC".index(stage)] // 2 and f >= 128),
                )
            seen += count
    for name, c in zip(PHASES, counts, strict=True):
        yield dict(
            population=population,
            arm="gradual" if gradual else "shuffled",
            stage=stage,
            phase=name,
            mean_rows=c["rows"] / c["tables"],
            mean_width=c["features"] / c["tables"],
            **c,
            inventory=digest,
            sequence=trace.hexdigest(),
        )


def compare(stage, population, windows):
    steps, digest = blocks(windows)
    a, b = [list(paired(stage, population, steps, digest, gradual=x)) for x in (False, True)]
    for k in a[0]:
        if type(a[0][k]) is int and sum(r[k] for r in a) != sum(r[k] for r in b):
            raise ValueError("order changed an exposure total")
    return [*a, *b]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        row
        for s in "ABC"
        for name, windows in zip(("original", height.VERSION), height.inventories(s), strict=True)
        for row in compare(s, name, windows)
    ]
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

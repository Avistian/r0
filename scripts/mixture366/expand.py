"""Complete nominal #366 proposal coverage offline, leaving scoring to a separate pass."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from math import comb
from pathlib import Path
from random import Random

MASSES = (6, 12, 18, 24)
SEED = 36651
LEVELS = tuple(product(("argmax", "source"), (1, 2)))


def cell(plan):
    return len(plan), sum(mode == "source" for _, mode, _ in plan)


def validate(plan, mass):
    if (
        len({f for f, _, _ in plan}) != len(plan)
        or sum(w for _, _, w in plan) != mass
        or any((mode, w) not in LEVELS for _, mode, w in plan)
    ):
        raise ValueError(f"Invalid {mass}% proposal: {plan}")


def gaps(names, plans, k):
    # Even three double-weight assignments fit the smallest mass.
    options = [[(f, mode, w) for mode, w in LEVELS] for f in names]
    missing = {t for groups in combinations(options, k) for t in product(*groups)}
    for plan in plans:
        missing.difference_update(combinations(plan, k))
    return missing


def cover(missing, names, mass, rng):
    """Seed each proposal with an uncovered tuple, then maximize new tuples per unit."""
    neighbors = defaultdict(set)
    for target in missing:
        for i, item in enumerate(target):
            neighbors[target[:i] + target[i + 1 :]].add(item)
    order = sorted(missing)
    rng.shuffle(order)
    for target in order:
        if target not in missing:
            continue
        k = len(target)
        plan = list(target)
        remaining = mass - sum(w for _, _, w in plan)
        used = {f for f, _, _ in plan}
        gains = Counter()
        for subset in combinations(plan, k - 1):
            gains.update(neighbors[subset])
        while remaining:
            item = max(
                (x for x in gains if x[0] not in used and x[2] <= remaining),
                key=lambda x: (gains[x] / x[2], x),
                default=None,
            )
            if item is None:
                # A sparse tail may have no further gaps sharing this prefix.
                f = rng.choice([n for n in names if n not in used])
                item = (f, rng.choice(("argmax", "source")), rng.randint(1, min(remaining, 2)))
            for subset in combinations(plan, k - 2):
                gains.update(neighbors[tuple(sorted((*subset, item)))])
            plan.append(item)
            used.add(item[0])
            remaining -= item[2]
        row = tuple(sorted(plan))
        for t in combinations(row, k):
            if t in missing:
                missing.remove(t)
                for i, item in enumerate(t):
                    neighbors[t[:i] + t[i + 1 :]].remove(item)
        yield row


def shard(path, mass):
    rng = Random(SEED + mass)
    original = [
        tuple(sorted(map(tuple, json.loads(line)["weights"])))
        for line in path.read_text().splitlines()
    ]
    for row in original:
        validate(row, mass)
    names = sorted({f for row in original for f, _, _ in row})
    if len(names) != 48:
        raise ValueError("Expected 48 catalogue families")
    cells = {(n, s) for n in range(mass // 2, mass + 1) for s in range(n + 1)}
    empty = sorted(cells.difference(map(cell, original)))
    extra = []
    for n, s in empty:
        modes = ["source"] * s + ["argmax"] * (n - s)
        rng.shuffle(modes)
        extra.append(
            tuple(
                sorted(
                    (f, modes[i], 1 + int(i < mass - n)) for i, f in enumerate(rng.sample(names, n))
                )
            )
        )
    missing = gaps(names, original, 2)
    before = len(missing)
    for row in extra:
        missing.difference_update(combinations(row, 2))
    extra.extend(cover(missing, names, mass, rng))
    summary = dict(
        original=len(original),
        distinct_original=len(set(original)),
        cells=len(cells),
        empty_before=len(empty),
        pairs_missing_before=before,
        pair_rows=len(extra) - len(empty),
    )
    return names, original, extra, summary


def expand(root):
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {m: pool.submit(shard, root / f"trial{m}.jsonl", m) for m in MASSES}
        runs = {m: job.result() for m, job in jobs.items()}
    names = runs[24][0]
    if any(run[0] != names for run in runs.values()):
        raise ValueError("Catalogue mismatch across masses")
    missing = gaps(names, (p for _, orig, _, _ in runs.values() for p in orig), 3)
    before = len(missing)
    for _, _, extra, _ in runs.values():
        for row in extra:
            missing.difference_update(combinations(row, 3))
    # Pool residual triples at the largest budget for higher packing density.
    residual = len(missing)
    triples = list(cover(missing, names, 24, Random(SEED)))
    runs[24][2].extend(triples)
    summary = dict(
        seed=SEED,
        scope="nominal proposals, no panel evaluation",
        pairs_per_mass=comb(len(names), 2) * 4**2,
        pooled_triples=comb(len(names), 3) * 4**3,
        triples_missing_before=before,
        triples_missing_after_pairs=residual,
        triple_rows_at_24=len(triples),
        masses={},
    )
    observed = set()
    for mass, (_, original, extra, info) in runs.items():
        for row in extra:
            validate(row, mass)
        all_rows = set(original + extra)
        if len(all_rows) != len(set(original)) + len(extra):
            raise ValueError("Duplicate expansion")
        pairs = set()
        for row in all_rows:
            pairs.update(combinations(row, 2))
            observed.update(combinations(row, 3))
        info.update(
            added=len(extra),
            pairs_missing_after=summary["pairs_per_mass"] - len(pairs),
            empty_after=info["cells"] - len(set(map(cell, all_rows))),
        )
        if info["pairs_missing_after"] or info["empty_after"]:
            raise ValueError("Incomplete mass coverage")
        summary["masses"][mass] = info
    summary["triples_missing_after"] = summary["pooled_triples"] - len(observed)
    if summary["triples_missing_after"]:
        raise ValueError("Incomplete pooled coverage")
    for mass, (_, _, extra, _) in runs.items():
        with (root / f"extra{mass}.jsonl").open("x") as stream:
            for row in extra:
                print(json.dumps({"weights": row}), file=stream)
    with (root / "design.json").open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    expand(parser.parse_args().root)

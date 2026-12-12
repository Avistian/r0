"""Cross family quotas with regression responses and context-based classification weights."""

import argparse
import csv
from pathlib import Path

import allocation
import numpy as np
from breadth_audit import TASKS
from numeric_screen import (
    EVERY,
    FLOORS,
    OFFSETS,
    PAIRS,
    load_test,
    matrix,
    measure,
    order,
    packet,
    role,
    source,
)
from numeric_validation import choose
from numeric_validation import packet as numeric
from scipy.stats import qmc


def quotas():
    # Bound analytic and latent quotas below scheduled counts. Never fill gaps by retrying.
    result = [(224, 9, 11, 18, 57, 12, 5)]
    for a, b, c, d, e in qmc.Sobol(5, scramble=True, seed=37200).random_base2(15):
        rest = (5 + int(45 * a), 4 + int(27 * b), 4 + int(22 * c), 4 + int(33 * d), 3 + int(10 * e))
        routing = 112 - sum(rest)
        row = (224, *rest[:3], routing, *rest[3:])
        if routing >= 8 and row not in result:
            result.append(row)
        if len(result) == 1024:
            return np.array(result)
    raise ValueError("short grid")


def settings():
    return np.array(
        [[12, 1.15, 1.2, 0.95, 1, 1, 1, 1]]
        + [
            [
                [4, 6, 8, 10, 12, 16, 20, 24, 32][int(z[0] * 9)],
                *np.round(
                    np.array([1.15, 1.2, 0.95, 1, 1, 1, 1])
                    * np.exp((z[1:] - 0.5) * (0.32 if j % 2 else 0.86)),
                    4,
                ),
            ]
            for j, z in enumerate(qmc.Sobol(8, scramble=True, seed=37201).random_base2(13))
        ]
    )


def rankings(pool, keys):
    x = matrix(pool, False)
    groups = np.array([role(z) for z in pool])
    w, r, c, _, _, _, _, corr = x.T
    masks = np.stack(
        [c == 0, (w > 16) & (w <= 32), w > 32, c >= 0.5, r < 0.65, corr >= 0.3, (c > 0) & (w > 32)]
    )
    for k in np.unique(keys[:, 0]):
        rank = order(x, "relative", neighbors=int(k))
        pos = np.empty(len(x))
        pos[rank] = np.arange(len(x)) + 1
        for i in np.flatnonzero(keys[:, 0] == k):
            priority = pos.copy()
            for mask, f in zip(masks, keys[i, 1:], strict=True):
                priority[mask] /= f
            idx = np.argsort(priority, kind="stable")
            yield i, [idx[groups[idx] == j] for j in range(3)]


def indices(pool, keys):
    ids = np.empty((len(keys), 672), dtype=np.int32)
    for i, parts in rankings(pool, keys):
        ids[i] = np.sort(
            np.concatenate([part[:n] for part, n in zip(parts, (280, 96, 296), strict=True)])
        )
    return ids


def classification(args, pair):
    balance = packet(args.balance)
    if pair in PAIRS:
        panels, raw = load_test(
            args.balance / "validation", pair, balance["plans"], offsets=OFFSETS
        )
        rows = raw["breadth"]
    else:
        panels, rows = source(args, pair)
    pool = sorted(
        [r for r in rows if r["task"] == TASKS[0] and r["accepted"]], key=lambda r: r["address"]
    )
    ids = indices(pool, settings())
    control = numeric(args.numeric)
    if [pool[i] for i in ids[0]] != choose(rows, control["core"], control["weights"][5]):
        raise ValueError("control mismatch")
    return panels, pool, ids


def run(args):
    folder = args.out / "grid1"
    folder.mkdir()
    with (folder / "quotas.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(allocation.FAMILIES)
        writer.writerows(quotas())
    for pair in allocation.PAIRS:
        allocation.run(
            (argparse.Namespace(**(vars(args) | dict(out=folder))), pair), allocation_grid=quotas
        )
    out = args.out / "clf1"
    out.mkdir()
    np.savetxt(out / "settings.csv", settings(), delimiter=",", fmt="%.5g")
    for pair in EVERY:
        panels, pool, ids = classification(args, pair)
        for seed, (a, b) in zip(pair, panels, strict=True):
            target = [r for r in a if r["accepted"] and r["task"] == TASKS[0]]
            n = min(len(target), sum(r["accepted"] and r["task"] == TASKS[0] for r in b), 672)
            values = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
            probes = measure(matrix(target, True), matrix(pool, True), ids, n, [0.01] * 4)
            np.savez(out / f"{seed}.npz", values=values, probes=probes)
            print(seed, values[0, 0], flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in [
        "root",
        "prior",
        "difficulty",
        "frontier",
        "breadth",
        "width",
        "balance",
        "numeric",
        "out",
    ]:
        p.add_argument(name, type=Path)
    return p


if __name__ == "__main__":
    run(arguments().parse_args())

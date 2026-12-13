"""Recount the nine-wide delivery's coverage via full distance matrices."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from concentrated import load
from effective import write_csv
from portfolio import ledger
from scipy.spatial.distance import cdist


def read(path):
    return json.loads(path.read_bytes())


def matrix(rows, task):
    keys = ("width", "rank", "categorical", "unique", "missing", "tail", "skew", "corr")
    return np.array(
        [[r["features"][k] for k in keys] for r in rows if r["task"] == task and r["accepted"]]
    )


def counts(x, y, n):
    if n < 4 or n > min(len(x), len(y)):
        raise ValueError("unmatched support size")
    result = []
    for rep in range(366, 386):
        a, b = [r[np.random.default_rng(rep).permutation(len(r))[:n]] for r in (x, y)]
        z = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        radius = np.partition(cdist(a / z, a / z), 3, axis=1)[:, 3]
        result.append(int((cdist(a / z, b / z).min(axis=1) <= radius).sum()))
    return result


def selection(o, j, folder, name="primary"):
    lookup = {r["address"]: r for part in load(o, j) for r in part}
    with (folder / f"{name}-delivery.csv").open() as stream:
        items = list(csv.DictReader(stream))
    if not len(lookup) == len(items) == len({int(r["address"]) for r in items}) == 1200:
        raise ValueError("wrong inventory")
    chosen = []
    for item in items:
        r = lookup[int(item["address"])]
        if (r["identity"], int(r["accepted"])) != (item["identity"], int(item["accepted"])) or item[
            "delivered"
        ] not in ("0", "1"):
            raise ValueError("changed proposal")
        if item["delivered"] == "1":
            if not r["accepted"]:
                raise ValueError("rejected delivery")
            chosen.append(r)
    roles = Counter(
        0 if r["operation"] == "native" else 1 if r["family"] == "graph-augmented" else 2
        for r in chosen
    )
    if (
        len({r["identity"] for r in chosen}) != 1008
        or Counter(r["task"] for r in chosen) != {"classification": 654, "regression": 354}
        or roles != {0: 504, 1: 96, 2: 408}
    ):
        raise ValueError("wrong task or mechanism split")
    return sorted(chosen, key=lambda r: r["address"])


def audit(o, j):
    folder = o / f"reduced{j}"
    if (
        not (folder / "done").exists()
        or read(folder / "choices.json")["policies"]["primary"]
        != read(o / "reduced-lock.json")["primary"]
    ):
        raise ValueError("incomplete or different policy")
    chosen = selection(o, j, folder)
    yield from recount(o, j, folder, chosen, "primary")


def recount(o, j, folder, chosen, name):
    with (folder / "control-family.csv").open() as stream:
        control = Counter()
        for row in csv.DictReader(stream):
            control[row["task"]] += int(row["delivered"])
    for task in ("classification", "regression"):
        y = matrix(chosen, task)
        for seed in range(37200 + 20 * j, 37220 + 20 * j, 10):
            base = o / f"bank{j}/{seed}"
            x = matrix(ledger(base / "anchor.jsonl"), task)
            b = matrix(ledger(base / "baseline.jsonl"), task)
            n = min(len(x), len(b), len(y), control[task])
            rec = read(folder / f"{seed}.json")[name]
            hits = counts(x, y, n)
            scores = np.array(hits) / n
            q = np.quantile(scores, 0.1)
            if (
                rec["after"][task]["n"] != n
                or abs(scores[0] - rec["after"][task]["coverage"]) > 0.000000501
                or abs(q - rec["sensitivity"][task]["q10"]) > 0.000000501
            ):
                raise ValueError("direct coverage disagreement")
            yield dict(
                block=j,
                seed=seed,
                task=task,
                n=n,
                primary=scores[0],
                q10=q,
                hits=" ".join(map(str, hits)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--last", type=int, choices=(34, 47), default=47)
    args = p.parse_args()
    write_csv(args.out, [r for j in range(32, args.last + 1) for r in audit(args.root, j)])

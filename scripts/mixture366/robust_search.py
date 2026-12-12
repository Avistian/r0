"""Rank every family-level variant on two discovery panels before opening the third."""

import argparse
import csv
import hashlib
import json
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from compare_catalog import scheduled
from confirm import digest
from replicate import recipes
from report import KEYS, LIMITS, TASKS, cost, support
from response import FAMILIES
from robust_control import PANELS, SOURCE, controls
from robust_draws import read
from scipy.spatial import cKDTree
from shortlist import assemble

LAWS = ("incumbent", "unmasked", "curved")
CENSUS = ("none", "plus6", "balanced6")
SCREENS = tuple(PANELS)[:2]
FRESH = tuple(PANELS)[2]
REPEATS = 20
DEFAULT = "0000000"


@cache
def grid():
    # Core never masks features. The original factor mechanism owns its own inputs.
    choices = [(0, 2) if i in (0, 6) else (0, 1, 2) for i in range(len(FAMILIES))]
    return tuple("".join(map(str, combination)) for combination in product(*choices))


def load(root, seed, panels=PANELS):
    folder = root / str(seed)
    offset = panels[seed]
    anchor = scheduled(folder, "anchor", "anchor", offset)
    native = scheduled(folder, "baseline", "baseline", offset)
    base = read(folder, offset)
    bank = controls(root, seed)
    variants = {"none": base}
    for key, plan in recipes(SOURCE).items():
        variants[key] = {law: assemble(rows, bank, plan) for law, rows in base.items()}
    return anchor, native, variants


def compose(variants, name):
    key, code = name.split("/")
    if key not in CENSUS or code not in grid():
        raise ValueError("unrecognized assignment")
    laws = dict(zip(FAMILIES, code, strict=True))
    pools = variants[key]
    return [pools[LAWS[int(laws.get(r["family"], 0))]][i] for i, r in enumerate(pools["incumbent"])]


def masks(anchor, pool, size, seed):
    def features(group):
        return np.array([[r["features"][k] for k in KEYS] for r in group])

    a = features(anchor)[np.random.default_rng(seed).permutation(len(anchor))[:size]]
    scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
    a = a / scale
    radius = cKDTree(a).query(a, k=4)[0][:, 3]
    neighbors = cKDTree(features(pool) / scale).query_ball_point(a, radius)
    bits = np.zeros((len(pool), size), dtype=np.uint8)
    for i, ids in enumerate(neighbors):
        bits[ids, i] = 1
    return np.packbits(bits, axis=1)


def coverage(anchor, native, pools, task, codes):
    # Reuse the exact same kNN predicate and sampling order as report.support.
    anchor = [r for r in anchor if r["task"] == task and r["accepted"]]
    size = min(len(anchor), sum(r["task"] == task and r["accepted"] for r in native))
    pool = []
    mapping = []
    for law in LAWS:
        indices = []
        for r in pools[law]:
            if r["task"] == task and r["accepted"]:
                indices.append(len(pool))
                pool.append(r)
            else:
                indices.append(-1)
        mapping.append(indices)
    mapping = np.array(mapping)
    families = np.array(
        [
            FAMILIES.index(r["family"]) if r["family"] in FAMILIES else len(FAMILIES)
            for r in pools["incumbent"]
        ]
    )
    selected = []
    for code in codes:
        index = mapping[np.array(list(map(int, code + "0")))[families], np.arange(len(families))]
        keep = index[index >= 0]
        if len(keep) < size:
            raise ValueError("matched denominator changed")
        selected.append(keep)
    values = np.empty((len(codes), REPEATS))
    for j in range(REPEATS):
        seed = 366 + j
        bits = masks(anchor, pool, size, seed)
        perms = {
            n: np.random.default_rng(seed).permutation(n)[:size] for n in set(map(len, selected))
        }
        for i, keep in enumerate(selected):
            hit = np.bitwise_or.reduce(bits[keep[perms[len(keep)]]], axis=0)
            values[i, j] = np.unpackbits(hit).sum() / size
    return values


def screen(root, seed):
    anchor, native, variants = load(root, seed)
    codes = grid()
    result = {}
    for key in CENSUS:
        scores = {task: coverage(anchor, native, variants[key], task, codes) for task in TASKS}
        for j, code in enumerate(codes):
            name = f"{key}/{code}"
            rows = compose(variants, name)
            ok = [r for r in rows if "scores" in r]
            clf = [r for r in ok if r["task"] == TASKS[0]]
            delivered = sum(r["accepted"] for r in ok)
            if min(len(ok), delivered) < LIMITS["tables"]:
                raise ValueError("insufficient volume")
            if j % 97 == 0 or code == codes[-1]:
                ref = support(dict(native=native, candidate=rows), anchor, {}, True)["candidate"]
                if any(round(scores[t][j, 0], 6) != ref[t]["coverage"] for t in TASKS):
                    raise ValueError("bitset and scalar support differ")
            identities = "|".join(r.get("identity", r.get("error", "")) for r in rows)
            result[name] = dict(
                content=hashlib.sha256(identities.encode()).hexdigest(),
                low_clf=float(np.quantile(scores[TASKS[0]][j], 0.10)),
                low_reg=float(np.quantile(scores[TASKS[1]][j], 0.10)),
                mean_clf=float(scores[TASKS[0]][j].mean()),
                mean_reg=float(scores[TASKS[1]][j].mean()),
                et=sum(r["accepted"] for r in clf) / len(clf),
                weak=sum(r["scores"]["gbdt"] < 0.02 for r in clf) / len(clf),
                seconds=sum(map(cost, rows)) / delivered,
            )
    return result


def rank(records):
    margins = [
        min(r[k] for r in records) - LIMITS[limit]
        for k, limit in (
            ("low_clf", "classification"),
            ("low_reg", "regression"),
            ("et", "pass_rate"),
        )
    ]
    margins.append(LIMITS["weak"] - max(r["weak"] for r in records))
    return (
        min(margins),
        sum(min(0, m) for m in margins),
        min(margins[:2]),
        min(r["mean_clf"] for r in records),
        -sum(r["seconds"] for r in records),
    )


def freeze(root):
    # This function must not consult the confirmation panel or any real descriptors.
    data = [screen(root, seed) for seed in SCREENS]
    names = sorted(data[0], key=lambda n: rank([d[n] for d in data]), reverse=True)
    if len(names) != 2916:
        raise ValueError("incomplete search")
    with (root / "discovery.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rank", "recipe", "worst_margin", "seed", *data[0][names[0]]])
        for pos, n in enumerate(names, 1):
            worst = rank([d[n] for d in data])[0]
            for seed, d in zip(SCREENS, data, strict=True):
                writer.writerow([pos, n, worst, seed, *d[n].values()])
    picks = {k: next(n for n in names if n.startswith(k + "/")) for k in CENSUS}
    sources = {
        str(p.relative_to(root)): digest(p)
        for seed in SCREENS
        for p in sorted((root / str(seed)).glob("*.jsonl"))
    }
    packet = dict(
        leader=names[0],
        picks=picks,
        proposals=len(names),
        distinct=len({tuple(d[n]["content"] for d in data) for n in names}),
        nonnegative=sum(rank([d[n] for d in data])[0] >= 0 for n in names),
        order=FAMILIES,
        laws=LAWS,
        seeds=SCREENS,
        resamples=REPEATS,
        confirmation=FRESH,
        base=digest(SOURCE / "incumbent.json"),
        hashes=sources,
        discovery=digest(root / "discovery.csv"),
    )
    with (root / "frozen.json").open("x") as f:
        print(json.dumps(packet, indent=1), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)

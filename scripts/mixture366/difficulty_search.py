"""Rank task difficulty variants by synthetic evidence alone."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from behavior import PROBES, compare
from compare_catalog import scheduled
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from portfolio import ledger
from report import KEYS, TASKS, support
from response import FAMILIES
from robust_control import SOURCE
from robust_report import save
from robust_search import LAWS, coverage
from screen import schedule

CODES = tuple("".join(p) for p in product("012", repeat=7))
OLD = "0000000"


def load(root, prior, seed):
    offset = {**DISCOVERY, **FRESH}[seed]
    folder = (root if seed in FRESH else prior / "next" if seed == 36740 else prior) / str(seed)
    anchor = scheduled(folder, "anchor", "anchor", offset)
    native = scheduled(folder, "baseline", "baseline", offset)
    choices = ledger(root / str(seed) / "choices.jsonl")
    pools = {key: [] for key in LAWS}
    for block, (i, f, k) in zip(choices, schedule(SOURCE / "incumbent.json", offset), strict=True):
        if set(block) != {"0", "1", "2"}:
            raise ValueError("unpaired variants")
        for j, key in enumerate(LAWS):
            r = block[str(j)]
            if (r["address"], r["seed"], r["family"], r["setting"], r["sha256"]) != (
                i,
                3660000 + i,
                f,
                k,
                block["0"]["sha256"],
            ):
                raise ValueError("changed schedule")
            pools[key].append(r)
    for rows in pools.values():
        rows.sort(key=lambda r: r["address"])
    return anchor, native, pools


def compose(pools, code):
    if code not in CODES:
        raise ValueError("invalid code")
    mapping = dict(zip(FAMILIES, [LAWS[int(c)] for c in code], strict=True))
    return [pools[mapping[r["family"]]][i] for i, r in enumerate(pools[LAWS[0]])]


def behavior_space(rows):
    # First four floors in robust_search are 1,.01,.01,.01. Scale first
    # dimension by 100 for the same .01 floor used by behavior.compare.
    records = []
    for r in rows:
        scores = np.clip([r["scores"][k] for k in PROBES], -1, 1)
        scores[0] *= 100
        features = dict(zip(KEYS, [*scores, 0.0, 0.0, 0.0, 0.0], strict=True))
        records.append(dict(r, features=features))
    return records


def screen(root, prior, seed):
    anchor, native, pools = load(root, prior, seed)
    x = [coverage(anchor, native, pools, t, CODES) for t in TASKS]
    probes = {k: behavior_space(v) for k, v in pools.items()}
    y = [coverage(behavior_space(anchor), native, probes, t, CODES) for t in TASKS]
    rows = {}
    for i, code in enumerate(CODES):
        variant = compose(pools, code)
        if i % 313 == 0 or i == len(CODES) - 1:
            ref = support(dict(native=native, v=variant), anchor, {}, True)
            for j, t in enumerate(TASKS):
                beh = compare({"native": native, "narrow/anchor": anchor, "v": variant}, t)["v"]
                if (
                    abs(beh["behavior"] - np.median(y[j][i])) > 1e-10
                    or round(x[j][i, 0], 6) != ref["v"][t]["coverage"]
                ):
                    raise ValueError("inconsistent scalar score")
        clf = [r for r in variant if r["task"] == TASKS[0]]
        rows[code] = dict(
            clf=float(np.median(x[0][i])),
            reg=float(np.median(x[1][i])),
            low_clf=float(np.quantile(x[0][i], 0.10)),
            low_reg=float(np.quantile(x[1][i], 0.10)),
            behavior_clf=float(np.median(y[0][i])),
            behavior_reg=float(np.median(y[1][i])),
            et=sum(r["accepted"] for r in clf) / len(clf),
            weak=sum(r["scores"]["gbdt"] < 0.02 for r in clf) / len(clf),
            delivered=sum(r["accepted"] for r in variant),
            content=hashlib.sha256("".join(r["identity"] for r in variant).encode()).hexdigest(),
        )
    save(root / f"screen-{seed}.json", rows)


def rank(rows):
    def low(k):
        return min(r[k] for r in rows)

    limits = min(
        low("et") - 0.90, 0.03 - max(r["weak"] for r in rows), (low("delivered") - 1000) / 1200
    )
    coverage_margin = min(low("low_clf") - 0.85, low("low_reg") - 0.8)
    behavior = min(low("behavior_clf"), low("behavior_reg"))
    # Penalize coverage shortfalls at twice the rate of behavior gains.
    return (
        min(limits, 0),
        min(coverage_margin, 0) * 2 + behavior,
        coverage_margin,
        low("behavior_reg"),
    )


def select(root):
    panels = {seed: json.loads((root / f"screen-{seed}.json").read_bytes()) for seed in DISCOVERY}
    records = {c: [d[c] for d in panels.values()] for c in CODES}
    order = sorted(CODES, key=lambda c: rank(records[c]), reverse=True)
    with (root / "ranking.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rank", "code", "panel", *records[OLD][0]])
        for i, c in enumerate(order, 1):
            for seed, r in zip(DISCOVERY, records[c], strict=True):
                writer.writerow([i, c, seed, *r.values()])
    save(
        root / "frozen.json",
        dict(
            leader=order[0],
            reference=OLD,
            order=FAMILIES,
            distinct=len({tuple(r["content"] for r in rows) for rows in records.values()}),
            volume_et_weak=sum(rank(r)[0] >= 0 for r in records.values()),
            all_limits=sum(rank(r)[0] >= 0 and rank(r)[2] >= 0 for r in records.values()),
            discovery=list(DISCOVERY),
            confirmation=list(FRESH),
            ranking=digest(root / "ranking.csv"),
            hashes={str(s): digest(root / str(s) / "choices.jsonl") for s in DISCOVERY},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--seed", type=int, choices=DISCOVERY)
    args = p.parse_args()
    if args.seed:
        screen(args.root, args.prior, args.seed)
    else:
        select(args.root)

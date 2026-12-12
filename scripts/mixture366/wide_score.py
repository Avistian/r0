"""Compare increasing width reservations against candidate 6 on identical references."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from allocation import matrix, order
from allocation_audit import statistics
from allocation_decision import gates
from balance_profiles import bucket, cell, hits, refine
from breadth_audit import TASKS, evidence, external, inputs
from core_share import role
from joint_validation import checked
from numeric_validation import metrics, packet, save, select, validate
from portfolio import ledger
from wide_joint import SOURCE, digest, jobs

BUDGETS = (0, 6, 12, 18, 24, 30, 36, 48, 60)


def ranked(rows, task):
    pool = sorted(
        [r for r in rows if r["task"] == task and r["accepted"]], key=lambda r: r["address"]
    )
    clf = task == TASKS[0]
    rank = order(matrix(pool, False), "relative", neighbors=12 if clf else 4)
    queue = []
    for score, i in enumerate(rank, 1):
        row = pool[i]
        f = row["features"]
        score = float(score)
        if clf:
            if f["categorical"] == 0:
                score /= 1.15
            if 16 < f["width"] <= 32:
                score /= 1.2
            if f["width"] > 32:
                score /= 0.95
        queue.append((score, row["address"], row))
    return [r for _, _, r in sorted(queue)]


def wide_order(extra, task):
    # Round-robin by active width band to prevent the smallest band taking every slot.
    rows = [r for r in extra if r["task"] == task and r["accepted"] and r["features"]["width"] > 64]
    bands = {}
    for r in rows:
        band = refine(r["features"]["width"], (0, 0))[0]
        bands.setdefault(band, []).append(r)
    return [bands[k][i] for i in range(len(rows)) for k in sorted(bands) if i < len(bands[k])]


def pick(regular, extra, budget):
    chosen = []
    for task, targets, factor in zip(TASKS, [(280, 96, 296), (224, 0, 112)], [2, 1], strict=True):
        count = budget * factor // 3
        fixed = extra[task][:count]
        if len(fixed) != count:
            raise ValueError("insufficient wide tasks")
        chosen.extend(fixed)
        for group, target in enumerate(targets):
            need = target - sum(role(r) == group for r in fixed)
            if need < 0:
                raise ValueError("infeasible role count")
            chosen.extend([r for r in regular[task] if role(r) == group][:need])
    if len(chosen) != 1008 or np.bincount([role(r) for r in chosen]).tolist() != [504, 96, 408]:
        raise ValueError("unmatched shares")
    return sorted(chosen, key=lambda r: r["address"])


def refined(rows, b, local):
    _, meta, arena = local
    result = {}
    for t in TASKS:
        pool = [r for r in rows if r["task"] == t and r["accepted"]]
        size = min(len(pool), sum(r["accepted"] and r["task"] == t for r in b))
        support = hits(pool, size)
        for group, entries in meta.items():
            targets = [refine(w, cell(w, m)) for task, _, w, m, _ in entries.values() if task == t]
            if targets:
                result[group + "_" + t] = sum(support[2, k] for k in targets) / 100
        targets = [
            refine(r["predictors"], bucket(r["predictors"], r["classes"]))
            for r in arena
            if (r["classes"] == 0) == (t == "regression")
        ]
        result["TabArena_" + t] = sum(support[3, k] for k in targets) / 100
    return result


def run(args):
    o, j = args.out, args.block
    root = o / f"wide{j}"
    path = root / "probe.jsonl"
    if json.loads((root / "receipt.json").read_bytes()) != dict(
        records=digest(path), settings=digest(SOURCE / "incumbent.json")
    ):
        raise ValueError("changed wide proposals")
    wide = list(ledger(path))
    for r, (i, f, k, width) in zip(wide, jobs(j), strict=True):
        if "error" in r:
            raise ValueError("source refusal, retain failed block")
        if (r["address"], r["family"], r["setting"], r["width"]) != (i, f, k, width):
            raise ValueError("wrong width schedule")
    offsets, panels, raw = checked(o / f"bank{j}", args.numeric, j)
    base = raw["breadth"]
    removed = set(np.random.default_rng([37203, j]).permutation(200)[:10])
    short = [r for i, r in enumerate(base) if i // 12 not in removed]
    ranked_short = {t: ranked(short, t) for t in TASKS}
    extra = {t: wide_order(wide, t) for t in TASKS}
    control = select(base, packet(args.numeric))["mix-6"]
    if pick({t: ranked(base, t) for t in TASKS}, extra, 0) != control:
        raise ValueError("control drift")
    folder = root / "audit"
    folder.mkdir()
    stats = {}
    profiles = {"control": control}
    for budget in BUDGETS:
        profiles[f"wide-{budget}"] = pick(ranked_short, extra, budget)
    for name, rows in profiles.items():
        ids = {r["identity"] for r in rows}
        records = [
            dict(r, delivered=r["identity"] in ids)
            for r in (base if name == "control" else short + wide)
        ]
        validate(records)
        if len(records) != 2400 or len(ids) != 1008:
            raise ValueError("incorrect proposal count")
        counts = evidence(folder, name, records, rows)["counts"]
        bands = Counter(refine(r["features"]["width"], (0, 0))[0] for r in rows)
        stats[name] = dict(counts=counts, bands=dict(bands), **statistics(rows))
    reports = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        report = metrics(dict(native=b, **profiles), a)
        save(folder / f"{seed}.json", report)
        reports.append(report)
    for name, row in stats.items():
        row.update(gates([row["counts"]], [r[name] for r in reports]))
    save(folder / "stats.json", stats)
    local = inputs(args)
    for seed, (a, b) in zip(offsets, panels, strict=True):
        save(folder / f"{seed}-open.json", external(profiles, a, b, *local))
        save(
            folder / f"{seed}-refined.json",
            {k: refined(v, b, local) for k, v in dict(native=b, **profiles).items()},
        )
    print(j, [k for k, v in stats.items() if v["pass"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

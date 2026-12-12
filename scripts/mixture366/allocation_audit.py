"""Audit matched family allocations against frozen regular and alternative draws."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation import FAMILIES, allocations, choose, matrix, order
from breadth_audit import TASKS, build, evidence, external, inputs, load_test
from confirm import digest
from effective import validate
from portfolio import ledger
from robust_report import metrics, save
from scipy.spatial.distance import pdist

PAIRS = ((36910, 36920), (36930, 36940))


def regression(root, folder, pair, base, settings):
    originals = {r["address"]: r for r in base if r["task"] == "regression"}
    result = {name: [] for name in settings}
    for seed in pair:
        path = folder / f"{seed}.jsonl"
        expected = dict(
            source=digest(root / "frozen.json"),
            choices=digest(folder / "choices.json"),
            records=digest(path),
            allocations={
                name: allocations()[setting[-1]].tolist() for name, setting in settings.items()
            },
        )
        if json.loads(path.with_suffix(".json").read_bytes()) != expected:
            raise ValueError("unmatched alternative")
        for group in ledger(path):
            if group.keys() != settings.keys():
                raise ValueError("unexpected alternatives")
            ref = originals.pop(group["sparse"]["address"])
            for name, r in group.items():
                if any(
                    r[k] != ref[k]
                    for k in ("address", "seed", "family", "setting", "task", "sha256")
                ):
                    raise ValueError("unmatched source")
                result[name].append(r)
    if originals:
        raise ValueError("incomplete proposals")
    return result


def selection(rows, k, q):
    ok = sorted([r for r in rows if r["accepted"]], key=lambda r: r["address"])
    rank = order(matrix(ok, False), "relative", neighbors=k)
    ids = choose([r["family"] for r in ok], rank, allocations()[[q]])[0]
    chosen = [ok[i] for i in ids]
    if [sum(r["family"] == f for r in chosen) for f in FAMILIES] != allocations()[q].tolist():
        raise ValueError("wrong allocation")
    return chosen


def statistics(delivered):
    reg = [r for r in delivered if r["task"] == "regression"]
    scores = np.array([r["scores"]["gbdt"] for r in reg])
    return dict(
        pairs=int((pdist(matrix(reg, True), "chebyshev") <= 0.05).sum()),
        hard=int((scores < 0.15).sum()),
        useful=int(((scores >= 0.02) & (scores <= 0.98)).sum()),
    )


def audit(args, pair):
    source = args.root / "frozen.json"
    frozen = json.loads(source.read_bytes())
    folder = args.out
    settings = json.loads((folder / "choices.json").read_bytes())["choices"]
    if settings != json.loads((folder / "ranking.json").read_bytes())["choices"]:
        raise ValueError("different ranking")
    offsets = {int(k): v for k, v in frozen["confirmation"].items()}
    data = args.root / "panels"
    if digest(source) != digest(data / "frozen.json"):
        raise ValueError("changed inventory")
    panels, raw = load_test(data, pair, frozen["plans"], offsets=offsets)
    base = raw["breadth"]
    inventories = {"breadth": build(base, frozen["plans"]["breadth"])[0]}
    classification = [r for r in inventories["breadth"] if r["task"] == TASKS[0]]
    alternatives = regression(args.root, folder, pair, base, settings)
    for name, rows in alternatives.items():
        raw[name] = [r for r in base if r["task"] == TASKS[0]] + rows
        inventories[name] = sorted(
            classification + selection(rows, *settings[name][-2:]), key=lambda r: r["address"]
        )
    dest = folder / str(pair[0])
    dest.mkdir()
    stats = {}
    for name, chosen in inventories.items():
        ids = {r["identity"] for r in chosen}
        records = [
            dict(r, delivered=r["identity"] in ids)
            for r in sorted(raw[name], key=lambda r: r["address"])
        ]
        validate(records)
        if len(records) != 2400 or len(ids) != 1008 or sum(r["delivered"] for r in records) != 1008:
            raise ValueError("wrong inventory size")
        stats[name] = dict(
            **statistics(chosen), counts=evidence(dest, name, records, chosen)["counts"]
        )
    save(dest / "stats.json", stats)
    local = inputs(args)
    for seed, (a, b) in zip(pair, panels, strict=True):
        report = metrics(dict(native=b, **inventories), a)
        save(
            dest / f"{seed}.json",
            {k: dict(after=v["after"], sensitivity=v["sensitivity"]) for k, v in report.items()},
        )
        save(dest / f"{seed}-open.json", external(inventories, a, b, *local))
        print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--pair", type=int, required=True, choices=[36910, 36930])
    args = p.parse_args()
    audit(args, (args.pair, args.pair + 10))

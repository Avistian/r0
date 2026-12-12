"""Recompute the four frozen settings, with separate quotas for narrow and wide proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation_audit import PAIRS
from breadth_audit import TASKS, build, evidence, external, inputs, load_test
from breadth_screen import matrix, order
from confirm import digest
from effective import validate
from portfolio import ledger
from robust_report import metrics, save
from width_draw import OFFSETS


def budget(extra, adaptive):
    slots = []
    for narrow, target in [(True, 24), (False, 30)]:
        available = [r for r in extra if r["accepted"] and (r["width"] == 4) == narrow]
        units = min(
            sum(r["task"] == task for r in available) // m
            for task, m in zip(TASKS, (2, 1), strict=True)
        )
        slots.append(min(target, 3 * units))
    if not adaptive and slots != [24, 30]:
        raise ValueError("insufficient accepted pool for fixed width quotas")
    return 1008 - sum(slots), *slots


def extend(base, extra, seed, *, adaptive=False):
    removed = set(np.random.default_rng(seed).permutation(200)[:10])
    short = [r for j, r in enumerate(base) if j // 12 not in removed]
    if len(short) != 2280 or len(extra) != 120:
        raise ValueError("unexpected proposal count")
    narrow = [r for r in extra if r["width"] == 4]
    wide = [r for r in extra if r["width"] > 4]
    chosen = []
    limits = budget(extra, adaptive)
    for task, m in zip(TASKS, (2, 1), strict=True):
        for group, n in zip((short, narrow, wide), limits, strict=True):
            if not n:
                continue
            part = [r for r in group if r["accepted"] and r["task"] == task]
            count = n * m // 3
            if len(part) < count:
                raise ValueError("insufficient accepted pool")
            rank = order(matrix(part, False), "relative", neighbors=min(len(part) - 1, 12))
            chosen.extend(part[j] for j in rank[:count])
    return short + extra, sorted(chosen, key=lambda r: r["address"])


def audit(args):
    root = args.root
    folder = root / "panels"
    source = root / "frozen.json"
    frozen = json.loads(source.read_bytes())
    if (
        digest(source) != digest(folder / "frozen.json")
        or {int(k): v for k, v in frozen["confirmation"].items()} != OFFSETS
    ):
        raise ValueError("changed schedule")
    plans = frozen["plans"]
    extra = list(ledger(root / "probe.jsonl"))
    if [r["address"] for r in extra] != list(range(88128, 88368)):
        raise ValueError("unexpected auxiliary bank")
    for r in extra:
        r["operation"] = (
            "native" if r["family"] == "graph-augmented" and r["task"] == "regression" else "curved"
        )
    args.out.mkdir(exist_ok=True)
    local = inputs(args)
    for idx, pair in enumerate(PAIRS):
        if args.pair and args.pair != pair[0]:
            continue
        panels, raw = load_test(folder, pair, plans, offsets=OFFSETS)
        inventories = {n: build(raw[n], p)[0] for n, p in plans.items()}
        for name in plans:
            new = "width-" + name
            raw[new], inventories[new] = extend(
                raw[name], extra[idx * 120 : (idx + 1) * 120], 36906 + idx, adaptive=args.adaptive
            )
        dest = args.out / str(pair[0])
        dest.mkdir()
        save(
            dest / "budget.json",
            dict(
                adaptive=args.adaptive,
                slots=budget(extra[idx * 120 : (idx + 1) * 120], args.adaptive),
            ),
        )
        stats = {}
        for name, selected in inventories.items():
            addresses = {r["address"] for r in selected}
            records = [dict(r, delivered=r["address"] in addresses) for r in raw[name]]
            validate(records)
            if len(records) != 2400 or len(addresses) != 1008:
                raise ValueError("invalid delivery")
            stats[name] = evidence(dest, name, records, selected)
        save(dest / "audit.json", stats)
        for seed, (a, b) in zip(pair, panels, strict=True):
            save(dest / f"{seed}-open.json", external(inventories, a, b, *local))
            save(dest / f"{seed}.json", metrics(dict(native=b, **inventories), a))
            print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--pair", type=int, choices=[36910, 36930])
    p.add_argument("--adaptive", action="store_true")
    audit(p.parse_args())

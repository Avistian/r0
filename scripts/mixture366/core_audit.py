"""Stress-test the delivery quotas alone and with fixed narrow and wide slots."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation_audit import PAIRS
from breadth_audit import FRESH, TASKS, TEST, evidence, external, inputs, load_test
from breadth_screen import matrix, order
from core_share import role
from effective import validate
from portfolio import ledger
from robust_report import metrics, save
from width_audit import budget
from width_draw import OFFSETS


def fill(rows, task, key, supplement):
    k, mode, n, c = key
    count = 672 if task == TASKS[0] else 336
    fixed = [r for r in supplement if r["task"] == task]
    candidates = sorted(
        [r for r in rows if r["accepted"] and r["task"] == task], key=lambda r: r["address"]
    )
    rank = order(matrix(candidates, False), "relative", neighbors=k)
    selected = list(fixed)
    for j, wanted in enumerate((n, c, count - n - c)):
        required = wanted - sum(role(r) == j for r in fixed)
        pool = [r for r in candidates if role(r) == j]
        if required < 0 or required > len(pool):
            raise ValueError("unavailable quota")
        if not required:
            continue
        if mode:
            ranked = order(matrix(pool, False), "relative", neighbors=k)
            selected.extend(pool[t] for t in ranked[:required])
        else:
            selected.extend([candidates[i] for i in rank if role(candidates[i]) == j][:required])
    if len(selected) != count:
        raise ValueError("invalid delivery count")
    return selected


def audit(args):
    settings = json.loads((args.out / "plans.json").read_bytes())
    local = inputs(args)
    for idx, pair in enumerate((*FRESH, *PAIRS)):
        if pair[0] not in args.pairs:
            continue
        challenge = pair in PAIRS
        root = args.root / "panels" if challenge else args.prior
        plans = json.loads((root / "frozen.json").read_bytes())["plans"]
        panels, raw = load_test(root, pair, plans, offsets=OFFSETS if challenge else TEST)
        variants = {"regular": (raw["breadth"], [], [])}
        if challenge:
            seed = 36906 + idx - 2
            removed = set(np.random.default_rng(seed).permutation(200)[:10])
            base = [r for j, r in enumerate(raw["breadth"]) if j // 12 not in removed]
            extra = list(ledger(args.root / "probe.jsonl"))[(idx - 2) * 120 : (idx - 1) * 120]
            for r in extra:
                r["operation"] = (
                    "native"
                    if r["family"] == "graph-augmented" and r["task"] == "regression"
                    else "curved"
                )
            fixed = []
            _, small, big = budget(extra, args.adaptive)
            for task, m in zip(TASKS, (2, 1), strict=True):
                for narrow, total in ((True, small), (False, big)):
                    if total == 0:
                        continue
                    group = [
                        r
                        for r in extra
                        if r["accepted"] and r["task"] == task and (r["width"] == 4) == narrow
                    ]
                    ranked = order(
                        matrix(group, False), "relative", neighbors=min(12, len(group) - 1)
                    )
                    fixed.extend(group[i] for i in ranked[: total * m // 3])
            if len(fixed) != small + big:
                raise ValueError("insufficient width slots")
            variants["width"] = base, extra, fixed
        folder = args.out / str(pair[0])
        folder.mkdir()
        inventories = {}
        stats = {}
        for prefix, (base, extra, fixed) in variants.items():
            for objective in ("margin", "behavior", "native"):
                plan = settings[objective]
                key = prefix + "-" + objective
                selected = sorted(
                    [r for t in TASKS for r in fill(base, t, plan[t], fixed)],
                    key=lambda r: r["address"],
                )
                ids = {r["address"] for r in selected}
                records = [dict(r, delivered=r["address"] in ids) for r in base + extra]
                validate(records)
                if (
                    len(ids) != 1008
                    or len(records) != 2400
                    or [sum(role(r) == i for r in selected) for i in range(3)]
                    != [plan[k] for k in ("native", "augmented", "other")]
                ):
                    raise ValueError("quota mismatch")
                inventories[key] = selected
                stats[key] = evidence(folder, key, records, selected)["counts"]
        save(folder / "stats.json", stats)
        for seed, (a, b) in zip(pair, panels, strict=True):
            scores = metrics(dict(native=b, **inventories), a)
            save(
                folder / f"{seed}.json",
                {
                    k: dict(after=v["after"], sensitivity=v["sensitivity"])
                    for k, v in scores.items()
                },
            )
            save(folder / f"{seed}-open.json", external(inventories, a, b, *local))
            print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--pairs", type=int, nargs="+", default=[36840, 36860, 36910, 36930])
    p.add_argument("--adaptive", action="store_true")
    audit(p.parse_args())

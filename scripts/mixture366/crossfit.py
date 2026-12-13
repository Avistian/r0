"""Estimate generalization of a larger synthetic support library with held-out inventories."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import concentrated
import numpy as np
from allocation import FLOORS, matrix, measure
from confirm import digest
from effective import write_csv
from exposure import quota
from historical import SETTINGS
from historical_grid import prior
from joint_validation import disjoint, partition
from portfolio import ledger
from report import TASKS
from robust_report import save
from routed_lock import pick
from single import options


def extra(o, j, seen):
    result = {task: [] for task in TASKS}
    files = {}
    for i in fit_blocks(j):
        root = o / f"bank{i}"
        for seed, offset in partition(i)[1].items():
            folder = root / str(seed)
            receipt = json.loads((folder / "receipt.json").read_bytes())
            if digest(root / "frozen.json") != receipt["frozen"]:
                raise ValueError("changed inventory")
            for name, add in [("anchor", 3600), ("baseline", 4800)]:
                path = folder / f"{name}.jsonl"
                sha = digest(path)
                if sha != receipt["files"][path.name]:
                    raise ValueError("bad fit file")
                files[str(path.relative_to(o))] = sha
                rows = ledger(path)
                if [r["address"] for r in rows] != list(range(offset + add, offset + add + 1200)):
                    raise ValueError("addresses")
                disjoint(seen, [r["sha256"] for r in rows], 1200)
                for task in TASKS:
                    result[task].append(
                        matrix([r for r in rows if r["accepted"] and r["task"] == task], False)
                    )
    return result, files


def training(o, w, j, data):
    seen = set((o / f"bank{j}/hashes").read_text().splitlines())
    seen.update(r["sha256"] for part in data[1:] for r in part)
    ref, files = prior(o, w, j, data)
    for path in files:
        disjoint(seen, [r["sha256"] for r in ledger(w / path)], 1200)
    extra_ref, extra_files = extra(o, j, seen)
    for t in TASKS:
        ref[t] += extra_ref[t]
    return ref, files, extra_files


def policies(reduced):
    return (
        [(9, 3, m, t, n) for m, t in ((3, 3), (3, 6), (6, 3)) for n in (264, 268, 272)]
        if reduced
        else [(12, 3, 3, 3, n) for n in (264, 268, 272)]
    )


def run(o, w, j, *, reduced=False):
    offsets, panels, *data = concentrated.inventory(o, w, j)
    ref, files, extra_files = training(o, w, j, data)
    folder = o / (f"reduced-grid{j}" if reduced else f"crossfit-grid{j}")
    folder.mkdir()
    hashes = {}
    for t in TASKS:
        grid = policies(reduced)
        chosen = options(data, ref, t, grid, allocation=quota, wide_priority=concentrated.priority)
        pool = [r for part in data for r in part if r["accepted"] and r["task"] == t]
        lookup = {r["address"]: i for i, r in enumerate(pool)}
        ids = np.array([[lookup[r["address"]] for r in rows] for rows in chosen.values()])
        for seed, (a, b) in zip(offsets, panels, strict=True):
            target = [r for r in a if r["accepted"] and r["task"] == t]
            n = min(len(target), sum(r["accepted"] and r["task"] == t for r in b), ids.shape[1])
            values = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
            rows = [
                dict(
                    zip(("wide", "narrow", "masked", "tail", "native", "label"), key, strict=True),
                    primary=r[0],
                    lower=np.quantile(r, 0.1),
                )
                for key, r in zip(chosen, values, strict=True)
            ]
            path = folder / f"{seed}-{t}.csv"
            write_csv(path, rows)
            hashes[path.name] = digest(path)
            print(j, seed, t, len(rows), flush=True)
    save(folder / "receipt.json", dict(files=hashes, original=files, extended=extra_files))


def fit_blocks(j):
    if j not in range(12) and j not in range(32, 48):
        raise ValueError("outside predeclared split")
    return [i for i in range(12) if i != j]


def exact_margin(previous, task, limit):
    # Each coverage is an integer count over n. For 20 seeds, q10 is a
    # 0.1/0.9 interpolation of two such values, hence an integer over 10n.
    entry = previous["after"][task]
    n = entry["n"]
    if not 4 <= n <= 1200:
        raise ValueError("invalid matched size")
    values = []
    for value, denominator in (
        (entry["coverage"], n),
        (previous["sensitivity"][task]["q10"], 10 * n),
    ):
        exact = round(value * denominator) / denominator
        if abs(exact - value) > 0.000000501:
            raise ValueError("inconsistent rounded count")
        values.append(exact)
    return min(values) - limit


def advance(choice, base):
    return (
        choice["passing"] == choice["panels"] == len(base) == 24
        and choice["quality"]
        and round(choice["worst"], 12) > round(min(base), 12)
        and round(choice["mean"], 12) > round(mean(base), 12)
    )


def freeze(o, *, reduced=False):
    panels = {t: [] for t in TASKS}
    base = []
    original = None
    files = {}
    extended = {}
    quality = True
    for j in range(12):
        d = o / (f"reduced-grid{j}" if reduced else f"crossfit-grid{j}")
        p = d / "receipt.json"
        files[str(p.relative_to(o))] = digest(p)
        receipt = json.loads(p.read_bytes())
        if original is None:
            original = receipt["original"]
        if original != receipt["original"]:
            raise ValueError("different source")
        expected = {
            f"bank{i}/{s}/{tag}.jsonl"
            for i in fit_blocks(j)
            for s in partition(i)[1]
            for tag in ("anchor", "baseline")
        }
        if set(receipt["extended"]) != expected:
            raise ValueError("wrong training split")
        for path, sha in receipt["extended"].items():
            if extended.setdefault(path, sha) != sha:
                raise ValueError("conflicting reference")
        parent = o / f"concentrated-development{j}"
        stats = json.loads((parent / "stats.json").read_bytes())["primary"]
        quality = quality and stats["et"] >= 0.90 and stats["weak"] <= 0.03
        for seed in partition(j)[1]:
            path = parent / f"{seed}.json"
            files[str(path.relative_to(o))] = digest(path)
            previous = json.loads(path.read_bytes())["primary"]
            margins = []
            for t, limit in zip(TASKS, (0.85, 0.80), strict=True):
                margins.append(exact_margin(previous, t, limit))
                path = d / f"{seed}-{t}.csv"
                if digest(path) != receipt["files"][path.name]:
                    raise ValueError("changed grid")
                scores = {}
                with path.open() as stream:
                    for row in csv.DictReader(stream):
                        key = tuple(
                            int(row[k])
                            for k in ("wide", "narrow", "masked", "tail", "native", "label")
                        )
                        if (
                            key in scores
                            or key[:-1] not in policies(reduced)
                            or key[5] not in range(6 if t == TASKS[0] else 12)
                        ):
                            raise ValueError("unexpected policy")
                        scores[key] = min(float(row["primary"]), float(row["lower"]))
                panels[t].append(scores)
            base.append(min(margins))
    choice = pick(*(panels[t] for t in TASKS))
    choice.update(
        quality=quality,
        files=files,
        reference=original,
        extended=extended,
        settings=SETTINGS,
        previous_worst=min(base),
        previous_mean=mean(base),
    )
    choice["advance"] = advance(choice, base)
    dest = o / ("reduced-lock.json" if reduced else "crossfit-precise-lock.json")
    if not dest.exists():
        save(dest, choice)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(choice)):
        raise ValueError("changed lock")
    return choice


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("--block", type=int, choices=range(12))
    p.add_argument("--reduced", action="store_true")
    args = p.parse_args()
    if args.block is not None:
        run(args.out, args.numeric, args.block, reduced=args.reduced)
    else:
        result = freeze(args.out, reduced=args.reduced)
        print(
            {
                k: v
                for k, v in result.items()
                if k not in ("files", "reference", "extended", "settings")
            }
        )

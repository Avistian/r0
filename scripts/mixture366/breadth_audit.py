"""Audit the frozen shortlist against independent scalar and real-profile reports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from arena366 import audit
from breadth_external import inventory
from breadth_rank import KEYS, read
from breadth_screen import PAIRS, TASKS, TEST, controls, select
from compare_catalog import scheduled
from confirm import digest
from extra_real import compare, contexts
from open_profiles import metadata, review
from portfolio import ledger
from report import breadth, groups, summary, support
from robust_control import SOURCE
from robust_report import metrics, save
from screen import schedule

FRESH = (tuple(TEST)[:2], tuple(TEST)[2:])


def load_test(root, pair, plans, *, offsets=TEST):
    panels = []
    raw = {name: [] for name in plans}
    for seed in pair:
        dest = root / str(seed)
        receipt = json.loads((dest / "receipt.json").read_bytes())
        if digest(root / "frozen.json") != receipt["frozen"] or any(
            digest(dest / k) != v for k, v in receipt["files"].items()
        ):
            raise ValueError("unmatched confirmation")
        for group, (i, f, k) in zip(
            ledger(dest / "choices.jsonl"),
            schedule(SOURCE / "incumbent.json", offsets[seed]),
            strict=True,
        ):
            if group.keys() != plans.keys():
                raise ValueError("changed shortlist")
            for name, r in group.items():
                if (r["address"], r["seed"], r["family"], r["setting"], r["sha256"]) != (
                    i,
                    3660000 + i,
                    f,
                    k,
                    group["incumbent"]["sha256"],
                ):
                    raise ValueError("bad choice schedule")
                raw[name].append(r)
        panels.append([scheduled(dest, k, k, offsets[seed]) for k in ("anchor", "baseline")])
    for rows in raw.values():
        rows.sort(key=lambda r: r["address"])
    return panels, raw


def load_dev(args, pair, plans):
    panels, records = controls(args.root / "grid", args.prior, args.difficulty, args.frontier, pair)
    return [(a, b) for a, b, _ in panels], {
        name: [select(c, *plan[c[0]["task"]][:3]) for c in records] for name, plan in plans.items()
    }


def build(raw, plan):
    selected = []
    for t in TASKS:
        *_, k, n = plan[t]
        selected.extend(dict(inventory(raw, k, t))[n])
    selected.sort(key=lambda r: r["address"])
    ids = {r["identity"] for r in selected}
    if len(ids) != len(selected) or len(ids) != plan[TASKS[0]][-1] or len(raw) != 2400:
        raise ValueError("unexpected delivery")
    records = [dict(r, delivered=r["identity"] in ids) for r in raw]
    return selected, records


def evidence(folder, name, rows, selected):
    groups({name: rows}, folder / f"{name}-family.csv", ("family", "task"))
    groups({name: rows}, folder / f"{name}-shape.csv", ("width", "task"))
    if "operation" in rows[0]:
        groups({name: rows}, folder / f"{name}-operation.csv", ("operation", "task"))
    with (folder / f"{name}-delivery.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["address", "identity", "accepted", "delivered"])
        for r in rows:
            writer.writerow([r["address"], r["identity"], int(r["accepted"]), int(r["delivered"])])
    return dict(
        counts=summary(rows),
        proposed=breadth(rows),
        accepted=breadth([r for r in rows if r["accepted"]]),
        delivered=breadth(selected),
    )


def external(rows, a, b, tables, meta, arena):
    samples = dict(native=b, **rows)
    profiles = review(meta, samples)
    tab = audit(arena, samples)
    output = {}
    for name, pool in rows.items():
        scores = {
            key.replace("-", "_"): v["profiles"][name]["mean_five"] for key, v in profiles.items()
        }
        for task in TASKS:
            scores["TabArena_" + task] = tab[task]["profiles"][name]["five"]
            data = compare(dict(anchor=a, baseline=b, best=pool), task, tables[task])
            scores["rows_" + task] = data["mean_hits"]["best"]
            scores["native_rows_" + task] = data["mean_hits"]["baseline"]
        output[name] = scores
    return output


def verify(root, seed, plans, results, real):
    for task in TASKS:
        path = f"{seed}-{task}.csv"
        grid = read(root / "grid" / path)
        opened = read(root / "external" / path)
        for name, plan in plans.items():
            settings = tuple(plan[task])
            r = results[name]
            scores = grid[settings]
            sens = r["sensitivity"][task]
            for k, val in (
                ("primary", r["after"][task]["coverage"]),
                ("q10", sens["q10"]),
                ("behavior", sens["behavior"]),
            ):
                if abs(scores[k] - val) > 1e-6:
                    raise ValueError(f"{seed} {name} {task} {k} mismatch")
            for k, v in opened[settings].items():
                if k not in KEYS and v != round(100 * real[name][k]):
                    raise ValueError(f"{seed} {name} {k} mismatch")


def audit_pair(args, pair, plans, inputs):
    development = pair in PAIRS
    panels, raw = load_dev(args, pair, plans) if development else load_test(args.root, pair, plans)
    folder = args.root / "audit" / str(pair[0])
    folder.mkdir(parents=True)
    inventories = {}
    stats = {}
    for name, plan in plans.items():
        selected, records = build(raw[name], plan)
        inventories[name] = selected
        stats[name] = evidence(folder, name, records, selected)
    save(folder / "audit.json", stats)
    for seed, (a, b) in zip(pair, panels, strict=True):
        group = dict(native=b, **inventories)
        report = metrics(group, a)
        raw_scores = support(dict(native=b, **raw), a, {}, False)
        accepted = support(dict(native=b, **raw), a, {}, True)
        repeats = [support(group, a, {}, True, seed=j) for j in range(386, 566)]
        for name in plans:
            r = report[name]
            for key in ("counts", "before", "checks"):
                r.pop(key)
            r.update(raw=raw_scores[name], accepted=accepted[name])
            values = np.array([[p[name][t]["coverage"] for t in TASKS] for p in repeats])
            r["extra180"] = dict(
                q10=np.quantile(values, 0.1, axis=0).tolist(),
                passing=int(np.all(values >= [0.85, 0.80], axis=1).sum()),
            )
        real = external(inventories, a, b, *inputs)
        if development:
            verify(args.root, seed, plans, report, real)
        save(folder / f"{seed}.json", report)
        save(folder / f"{seed}-open.json", real)
        print(seed, flush=True)


def inputs(args):
    desc = SOURCE.parent / "robust/tabarena.csv"
    files = {p.name: digest(p) for p in (desc, *args.paths)}
    if files != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"]:
        raise ValueError("unexpected metadata")
    with desc.open() as stream:
        arena = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    tables = {t: {} for t in TASKS}
    for t, name, draws in contexts(args.cache, args.openml):
        tables[t][name] = draws
    if [len(tables[t]) for t in TASKS] != [14, 3]:
        raise ValueError("changed real samples")
    return tables, metadata(args.paths), arena


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--pair", type=int)
    args = p.parse_args()
    plans = json.loads((args.root / "frozen.json").read_bytes())["plans"]
    local = inputs(args)
    for pair in (*PAIRS, *FRESH):
        if args.pair is None or args.pair == pair[0]:
            audit_pair(args, pair, plans, local)

"""Measure delivery, probe diversity and matched support after freezing the shortlist."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from arena366 import audit
from compare_catalog import scheduled
from confirm import digest
from diversity366 import PAIRS, RECIPES, banks, selections
from diversity_draw import TEST
from extra_real import compare, contexts
from open_profiles import metadata, review
from portfolio import ledger
from report import TASKS, breadth, groups, summary, support
from robust_control import SOURCE
from robust_report import metrics, save
from screen import schedule

PICK = "none/2111112/relative/1008"


def fresh(root, index):
    panels = []
    for seed, offset in TEST.items():
        dest = root / str(seed)
        receipt = json.loads((dest / "receipt.json").read_bytes())
        for name in ("anchor", "baseline", "choices"):
            file = dest / f"{name}.jsonl"
            if digest(file) != receipt[file.name]:
                raise ValueError("changed panel")
        blocks = ledger(dest / "choices.jsonl")
        rows = []
        for block, (i, f, k) in zip(
            blocks, schedule(SOURCE / "incumbent.json", offset), strict=True
        ):
            if len(block) != 2 or block[0]["sha256"] != block[1]["sha256"]:
                raise ValueError("unpaired raw input")
            r = block[index]
            if (r["address"], r["seed"], r["family"], r["setting"]) != (i, 3660000 + i, f, k):
                raise ValueError("changed schedule")
            rows.append(r)
        a = scheduled(dest, "anchor", "anchor", offset)
        b = scheduled(dest, "baseline", "baseline", offset)
        panels.append((a, b, sorted(rows, key=lambda r: r["address"])))
    return panels


def delivered(raw, selected):
    ids = {r["address"] for r in selected}
    if len(ids) != 1008 or len(raw) != 2400 or len({r["address"] for r in raw}) != 2400:
        raise ValueError("unexpected population")
    records = [dict(r, delivered=r["address"] in ids) for r in raw]
    if any(r["delivered"] and not r["accepted"] for r in records):
        raise ValueError("rejected delivery")
    return records


def packet(root, prior, frontier, pair):
    if pair == tuple(TEST):
        fallback, panels = [fresh(root, i) for i in range(2)]
    else:
        fallback, panels = [banks(prior, frontier, pair, r) for r in RECIPES]
    raw = [r for _, _, rows in panels for r in rows]
    start = time.monotonic()
    selected = dict(selections(raw, "relative"))[1008]
    elapsed = time.monotonic() - start
    random = dict(selections(raw, "random"))[1008]
    return panels, fallback, raw, selected, random, elapsed


def confirm(out, pair, raw, selected, random, elapsed):
    records = delivered(raw, selected)
    key = pair[0]
    groups({"candidate": records}, out / f"{key}-family.csv", ("family", "task"))
    groups({"candidate": records}, out / f"{key}-shape.csv", ("width", "task"))
    with (out / f"{key}-delivery.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["address", "identity", "accepted", "delivered"])
        for r in records:
            writer.writerow([r["address"], r["identity"], int(r["accepted"]), int(r["delivered"])])
    stats = {
        name: breadth(rows)
        for name, rows in {
            "proposed": raw,
            "accepted": [r for r in raw if r["accepted"]],
            "random": random,
            "selected": selected,
        }.items()
    }
    save(
        out / f"{key}-audit.json",
        dict(pair=pair, selection_s=elapsed, counts=summary(records), breadth=stats),
    )


def run(args):
    root = args.root
    folder = root / "expanded"
    ranking = json.loads((folder / "ranking.json").read_bytes())
    if ranking["leader"] != PICK or any(
        digest(folder / n) != h for n, h in ranking["hashes"].items()
    ):
        raise ValueError("changed search")
    out = args.out
    out.mkdir()
    if args.external:
        cache, openml, *paths = args.external
        desc = SOURCE.parent / "robust/tabarena.csv"
        files = {p.name: digest(p) for p in (desc, *paths)}
        if files != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"]:
            raise ValueError("unexpected metadata")
        with desc.open() as stream:
            arena = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        tables = {t: {} for t in TASKS}
        for t, name, draws in contexts(cache, openml):
            tables[t][name] = draws
        if [len(tables[t]) for t in TASKS] != [14, 3]:
            raise ValueError("changed audit sample")
    for pair in PAIRS if args.discovery else (tuple(TEST),):
        panels, fallback, raw, selected, random, elapsed = packet(
            root, args.prior, args.frontier, pair
        )
        if not args.external:
            confirm(out, pair, raw, selected, random, elapsed)
        for seed, (a, b, base), (_, _, old) in zip(pair, panels, fallback, strict=True):
            panel = dict(native=b, fallback=old, unthinned=base, random=random, selected=selected)
            if args.external:
                real = {}
                for name, rows in panel.items():
                    if name == "native":
                        continue
                    real[name] = {}
                    for task in TASKS:
                        data = compare(dict(anchor=a, baseline=b, best=rows), task, tables[task])
                        if name != "selected":
                            data.pop("by_table")
                        real[name][task] = data
                save(out / f"{seed}-rows.json", real)
                save(out / f"{seed}-open.json", review(metadata(paths), panel))
                save(out / f"{seed}-arena.json", audit(arena, panel))
            else:
                result = metrics(panel, a)
                for name in ("random", "selected"):
                    # Scores on delivered rows only. Raw ET and weak counts live in the pair audit.
                    for k in ("before", "counts", "checks"):
                        result[name].pop(k)
                matches = [support(panel, a, {}, True, seed=k) for k in range(386, 566)]
                for name, entry in result.items():
                    data = np.array([[m[name][t]["coverage"] for t in TASKS] for m in matches])
                    entry["extra180"] = dict(
                        q10=np.quantile(data, 0.1, axis=0).tolist(),
                        mean=data.mean(axis=0).tolist(),
                        passing=int(np.all(data >= [0.85, 0.80], axis=1).sum()),
                    )
                save(out / f"{seed}.json", result)
            print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "frontier", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--discovery", action="store_true")
    p.add_argument("--external", type=Path, nargs=5)
    run(p.parse_args())

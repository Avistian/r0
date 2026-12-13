"""Append 110 pooled schedules to the common six-panel diagnostic comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from confirm import digest
from diversity366 import METHODS, PAIRS, PANELS, RECIPES, banks, selections
from extra_real import contexts
from frontier_check import check, original
from frontier_external import measure
from frontier_save import frontier
from frontier_synthetic import read
from open_profiles import metadata
from report import TASKS, summary
from robust_control import SOURCE
from robust_report import save


def append(root, out, seed, kind, rows):
    name = f"{kind}-{seed}.csv"
    source = root / "full" / name
    manifest = json.loads((SOURCE.parent / "frontier/manifest-6.json").read_bytes())
    if digest(source) != manifest["files"][name]:
        raise ValueError("unexpected prior panel")
    with (out / name).open("x") as stream:
        stream.write(source.read_text())
        csv.writer(stream, lineterminator="\n").writerows(rows)


def extend(args, pair, panels, arena, tables):
    synth = {s: [] for s in pair}
    trials = {}
    for recipe in RECIPES:
        bank = banks(args.prior, args.frontier, pair, recipe)
        raw = [r for _, _, rows in bank for r in rows]
        counts = summary(raw)
        saved = args.root / "expanded" / f"{pair[0]}-{recipe.split('/')[1]}.json"
        scores = json.loads(saved.read_bytes())["scores"]
        for method in METHODS:
            for n, rows in selections(raw, method):
                key = f"{method}/{n}"
                name = f"pool/{recipe.split('/')[1]}/{key}"
                trials[name] = rows
                for s in pair:
                    after, q, _ = scores[str(s)][key]
                    narrow = sum(r["features"]["width"] <= 4 for r in rows)
                    masked = sum(r["features"]["missing"] > 0 for r in rows)
                    synth[s].append(
                        [
                            name,
                            *after,
                            *q,
                            n,
                            counts["clf"],
                            counts["clf_pass"],
                            counts["weak"],
                            narrow,
                            masked,
                        ]
                    )
    for seed, (a, b, _) in zip(pair, bank, strict=True):
        pool = [dict(accepted=False, task="padding", classes=0)]
        refs = {}
        ix = np.zeros((len(trials) + 1, 1920), dtype=np.int32)
        for i, rows in enumerate([b, *trials.values()]):
            for j, r in enumerate(rows):
                if id(r) not in refs:
                    refs[id(r)] = len(pool)
                    pool.append(r)
                ix[i, j] = refs[id(r)]
        data = [measure(t, a, pool, ix, panels, arena, tables[t]) for t in TASKS]
        fields = data[0][0] + data[1][0]
        hits = np.column_stack([d[1] for d in data])
        prev = read(args.frontier / "full" / f"external-{seed}.csv")["native"]
        if fields != list(prev) or list(hits[0]) != list(prev.values()):
            raise ValueError("unmatched native counts")
        external = [[k, *v] for k, v in zip(trials, hits[1:], strict=True)]
        append(args.frontier, args.out, seed, "external", external)
        append(args.frontier, args.out, seed, "synthetic", synth[seed])
        print(seed, len(trials), flush=True)


def verify(args):
    folder = args.out / "frontiers"
    folder.mkdir()
    for seeds in (PANELS[:4], PANELS):
        save(
            folder / f"manifest-{len(seeds)}.json",
            frontier(args.out, folder, seeds, expected=12991),
        )
    for seed in PANELS:
        rows = read(args.out / f"external-{seed}.csv")
        ref = args.root / "dev-external"

        def source(kind, ref=ref, seed=seed):
            return json.loads((ref / f"{seed}-{kind}.json").read_bytes())

        for method, profile in [("random", "random"), ("relative", "selected")]:
            actual = rows[f"pool/2111112/{method}/1008"]
            expected = {
                k.replace("-", "_"): v["profiles"][profile]["mean_five"]
                for k, v in source("open").items()
            }
            expected.update(
                {
                    "TabArena_" + k: v["profiles"][profile]["five"]
                    for k, v in source("arena").items()
                }
            )
            expected.update(
                {"rows_" + k: v["mean_hits"]["best"] for k, v in source("rows")[profile].items()}
            )
            if actual != {k: round(v * 100) for k, v in expected.items()}:
                raise ValueError("scalar mismatch")
    save(
        folder / "verified.json",
        dict(
            scalar=original(args.out), additional=108, fronts=[check(args.out, k) for k in (4, 6)]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "frontier", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    args = p.parse_args()
    args.out.mkdir()
    desc = SOURCE.parent / "robust/tabarena.csv"
    files = {f.name: digest(f) for f in [desc, *args.paths]}
    if files != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"]:
        raise ValueError("unexpected metadata")
    with desc.open() as stream:
        arena = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    tables = {t: [] for t in TASKS}
    for task, _, draws in contexts(args.cache, args.openml):
        tables[task].append(draws)
    if list(map(len, tables.values())) != [14, 3]:
        raise ValueError("changed table count")
    for pair in PAIRS:
        extend(args, pair, metadata(args.paths), arena, tables)
    verify(args)

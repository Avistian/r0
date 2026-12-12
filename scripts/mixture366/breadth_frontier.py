"""Combine independently measured task settings only at identical delivery budgets."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from breadth_rank import BASE, KEYS, read
from breadth_screen import SIZES, TASKS
from confirm import digest
from frontier_panels import PANELS
from frontier_save import frontier
from frontier_synthetic import read as old_rows
from robust_control import SOURCE
from robust_report import save


def label(a, b):
    if a[-1] != b[-1] or b[0] != 200:
        raise ValueError("unmatched budgets")
    if a[:-1] == b[:-1] == BASE[:-1] and a[-1] in (1008, 1440):
        return f"pool/2111112/relative/{a[-1]}"
    return "mix/" + str(a[-1]) + "/" + "/".join("-".join(map(str, k)) for k in (a[:-1], b[1:-1]))


def append(root, prior, seed):
    old = prior / "combined"
    out = root / "combined"
    manifest = json.loads((SOURCE.parent / "selection/manifest-6.json").read_bytes())
    frozen = json.loads((root / "frozen.json").read_bytes())
    paths = [f"{seed}-{task}.csv" for task in TASKS]
    if any(digest(root / "grid" / p) != frozen["files"][p] for p in paths):
        raise ValueError("unmatched synthetic evidence")
    x, y = [read(root / "grid" / p) for p in paths]
    u, v = [read(root / "external" / p) for p in paths]
    if list(x) != list(u) or list(y) != list(v):
        raise ValueError("unmatched external settings")
    for kind in ("external", "synthetic"):
        source = old / f"{kind}-{seed}.csv"
        if digest(source) != manifest["files"][source.name]:
            raise ValueError("changed prior leaderboard")
        tables = old_rows(source)
        fields = list(tables["native"])
        with (out / source.name).open("x") as stream:
            stream.write(source.read_text())
            writer = csv.writer(stream, lineterminator="\n")
            for n in SIZES:
                for a, b in product([k for k in x if k[-1] == n], [k for k in y if k[-1] == n]):
                    name = label(a, b)
                    if kind == "external":
                        values = [int(t[k]) for t in (u[a], v[b]) for k in t if k not in KEYS]
                    else:
                        c, r = x[a], y[b]
                        values = [
                            c["primary"],
                            r["primary"],
                            c["q10"],
                            r["q10"],
                            n,
                            1600,
                            int(c["accepted"]),
                            int(c["weak"]),
                            int(c["narrow"] + r["narrow"]),
                            int(c["masked"] + r["masked"]),
                        ]
                    if name in tables:
                        if any(
                            abs(tables[name][k] - value) > 1e-6
                            for k, value in zip(fields, values, strict=True)
                        ):
                            raise ValueError(f"{seed} {kind} {name} mismatch")
                    else:
                        writer.writerow([name, *values])
    print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    args = p.parse_args()
    out = args.root / "combined"
    out.mkdir()
    for seed in PANELS:
        append(args.root, args.prior, seed)
    folder = out / "frontiers"
    folder.mkdir()
    for seeds in (PANELS[:4], PANELS):
        save(folder / f"manifest-{len(seeds)}.json", frontier(out, folder, seeds, expected=120989))

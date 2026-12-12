"""Audit visible-column variants on benchmark descriptors after the paired comparison."""

import argparse
import csv
import json
from pathlib import Path

from arena366 import audit
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from difficulty_search import compose, load
from open_profiles import metadata, review
from portfolio import ledger
from robust_control import SOURCE
from robust_report import save


def profiles(root, prior, paths):
    desc = SOURCE.parent / "robust/tabarena.csv"
    if digest(desc) != json.loads((SOURCE.parent / "robust/arena.json").read_bytes())["table"]:
        raise ValueError("unexpected descriptors")
    with desc.open() as f:
        tasks = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    out = {}
    for seed in (*DISCOVERY, *FRESH):
        _, baseline, pools = load(root, prior, seed)
        old = compose(pools, "0000000")
        combined = compose(pools, "2222222")
        panel = dict(native=baseline, incumbent=old, both=combined)

        def read(name, seed=seed):
            file = root / name / f"{seed}.jsonl"
            if digest(file) != json.loads(file.with_suffix(".json").read_bytes())["sha256"]:
                raise ValueError("changed draws")
            return ledger(file)

        rows = read("crossed")
        changed = read("visible")
        indices = [j for j, (_, _, mode) in enumerate(rows) if mode == "narrow"]
        panel["features"] = [r[0] for r in rows]
        panel["noise"] = [r[1] for r in rows]
        panel["intact"] = [
            a if mode == "narrow" else x for a, (x, _, mode) in zip(old, rows, strict=True)
        ]
        for arm, label in enumerate(("same", "four")):
            subset = dict(zip(indices, [r[arm] for r in changed], strict=True))
            panel[label] = [subset.get(j, r) for j, r in enumerate(old)]
            panel[label + "_combined"] = [subset.get(j, r[0]) for j, r in enumerate(rows)]
        for group in panel.values():
            if len(group) != 1200 or len({r["address"] for r in group}) != 1200:
                raise ValueError("incomplete sample")
        data = review(metadata(paths), panel)
        arena = audit(tasks, panel)
        out[seed] = {
            name: {
                **{key: item["profiles"][name]["mean_five"] for key, item in data.items()},
                **{"TabArena-" + k: v["profiles"][name]["five"] for k, v in arena.items()},
            }
            for name in panel
        }
    save(
        root / "profiles.json",
        dict(files={p.name: digest(p) for p in (desc, *paths)}, coverage=out),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    args = p.parse_args()
    profiles(args.root, args.prior, args.paths)

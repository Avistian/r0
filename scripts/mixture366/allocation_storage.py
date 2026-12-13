"""Regenerate the selected regression policy and check the full compact inventory."""

import argparse
import json
import os
from pathlib import Path

from allocation_audit import regression, selection
from breadth_audit import load_test
from breadth_external import inventory
from diversity_inventory import verify
from diversity_storage import prepare
from upstream import install
from width_draw import OFFSETS


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    root = args.root / "panels"
    plans = json.loads((root / "frozen.json").read_bytes())["plans"]
    pair = (args.pair, args.pair + 10)
    _, raw = load_test(root, pair, plans, offsets=OFFSETS)
    settings = json.loads((args.audit / "choices.json").read_bytes())["choices"]
    name = json.loads((args.audit / "decision.json").read_bytes())["regression_choice"]
    shape, noise, k, q = settings[name]
    rows = regression(args.root, args.audit, pair, raw["breadth"], settings)[name]
    rows += [r for r in raw["breadth"] if r["task"] == "classification"]
    rows.sort(key=lambda r: r["address"])
    c = plans["breadth"]["classification"]
    variant = dict(classification=c[:3], regression=[200, shape, noise])

    def choose(records):
        clf = dict(inventory(records, c[-2], "classification"))[1008]
        reg = selection([r for r in records if r["task"] == "regression"], k, q)
        return sorted(clf + reg, key=lambda r: r["address"])

    path = args.audit / str(args.pair) / f"{name}-delivery.csv"
    prepare(args.out, rows, path, variant=variant, selector=choose)
    verify(args.out, path, {r["address"]: r for r in rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "audit", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--pair", type=int, choices=(36910, 36930), required=True)
    run(p.parse_args())

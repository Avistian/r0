"""Reallocate unchanged responses between tasks across seven development inventories."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import core_external
import core_share
from allocation_audit import PAIRS
from breadth_audit import FRESH, TEST, load_test
from width_draw import OFFSETS

GROUPS = (*core_share.PAIRS, *FRESH, *PAIRS)


def grid(task):
    if task == "classification":
        return [(n, c) for n in range(208, 353, 8) for c in range(0, 97, 8) if n + c <= 404]
    return [(n, 0) for n in range(152, 297, 4)]


def source(args, pair):
    if pair in core_share.PAIRS:
        return core_share.original(args, pair)
    root = args.breadth if pair in FRESH else args.width / "panels"
    plans = json.loads((root / "frozen.json").read_bytes())["plans"]
    panels, raw = load_test(root, pair, plans, offsets=TEST if pair in FRESH else OFFSETS)
    return panels, raw["breadth"]


def screen(job):
    core_share.run(job, source=source, grid=grid)


def run(args):
    if not args.out.exists():
        args.out.mkdir()
        with mp.get_context("fork").Pool(5) as pool:
            pool.map(screen, [(args, pair) for pair in GROUPS])
    result = core_share.rank(args.out, GROUPS)
    if result.pop("counts") != [1356, 222]:
        raise ValueError("unexpected grid")
    path = args.out / "plans.json"
    if not path.exists():
        path.write_text(json.dumps(result, indent=1))
    if json.loads(path.read_bytes()) != json.loads(json.dumps(result)):
        raise ValueError("changed shortlist")
    core_external.run(args, source=source, grid=grid, pairs=GROUPS, expected=(90972, 774))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "prior",
        "difficulty",
        "frontier",
        "breadth",
        "width",
        "out",
        "cache",
        "openml",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())

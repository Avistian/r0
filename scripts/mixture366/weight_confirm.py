"""Compare the additional locked classifier against the same candidate 6 and native."""

import argparse
import json
from pathlib import Path

from confirm import digest
from joint_validation import checked
from numeric_validation import packet, select
from shape_confirm import audit
from shape_screen import bank
from shape_weights import selection


def assemble(pool, choices, by_policy, policy):
    key = tuple(policy[:4])
    if key not in choices:
        return {}
    ids = by_policy[str(policy[-1])][list(choices).index(key)]
    rows = [pool[i] for i in ids] + [r for r in choices[key] if r["task"] == "regression"]
    return {"primary": sorted(rows, key=lambda r: r["address"])}


def run(args):
    o, w, j = args.out, args.numeric, args.block
    prefix = "dense" if args.dense else "weighted"
    path = o / ("dense-lock.json" if args.dense else "weight-lock.json")
    if digest(path) != args.sha:
        raise ValueError("changed classifier lock")
    policy = json.loads(path.read_bytes())["primary"]
    if args.dense:
        from dense import inventory

        data = inventory(o, w, j)
    else:
        data = bank(o, w, j)
    offsets, panels, pool, choices, by_policy = selection(o, w, j, inventory=data)
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    base, wide, shape = data[2:]
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    chosen.update(assemble(pool, choices, by_policy, policy))
    audit(
        args,
        o / f"{prefix}{j}",
        {"primary": policy},
        chosen,
        regular,
        base + wide + shape,
        offsets,
        panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sha")
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12, 48))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    p.add_argument("--dense", action="store_true")
    run(p.parse_args())

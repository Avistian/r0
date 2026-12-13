"""Reapply one single-budget policy without replacements, retries or fallback substitutions."""

import argparse
import json
from pathlib import Path

from confirm import digest
from joint_rank import classification
from joint_validation import checked
from numeric_validation import packet, select
from report import TASKS
from routed_grid import load, options
from shape_confirm import audit


def delivery(rows, settings, policy):
    result = []
    for task, label in zip(TASKS, policy[-2:], strict=True):
        key = tuple(policy[:5])
        pool, choices = options(rows, task, settings, [key])
        ids = choices.get((*key, label))
        if ids is None:
            return {}
        result.extend(pool[i] for i in ids)
    return {"primary": sorted(result, key=lambda r: r["address"])}


def run(args):
    o, w, j = args.out, args.numeric, args.block
    path = o / "route-lock.json"
    if digest(path) != args.sha:
        raise ValueError("changed routing lock")
    decision = json.loads(path.read_bytes())
    policy = decision["primary"]
    settings = classification(o)
    if decision["weights"] != settings[str(policy[-2])]:
        raise ValueError("changed ranking")
    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    regular = raw["breadth"]
    rows, _ = load(o, j)
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    chosen.update(delivery(rows, settings, policy))
    audit(
        args,
        o / f"routed{j}",
        {"primary": policy},
        chosen,
        regular,
        rows,
        offsets,
        panels,
        budget=1200,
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
    run(p.parse_args())

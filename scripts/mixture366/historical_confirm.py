"""Reapply one frozen ranking on unused source banks, including refusals."""

import argparse
import json
from pathlib import Path

from confirm import digest
from dense import inventory
from historical import SETTINGS, options
from historical_grid import prior
from joint_validation import checked
from numeric_validation import packet, select
from report import TASKS
from shape_confirm import audit


def delivery(data, reference, policy):
    key = tuple(policy[:4])
    result = []
    for task, label in zip(TASKS, policy[4:], strict=True):
        candidate = options(data, reference, task, [key], [label]).get((*key, label))
        if not candidate:
            return {}
        result.extend(candidate)
    return dict(primary=sorted(result, key=lambda r: r["address"]))


def run(args):
    o, w, j = args.out, args.numeric, args.block
    offsets, panels, *data = inventory(o, w, j)
    reference, files = prior(o, w, j, data)
    if j < 12:
        if args.sha != "pilot":
            raise ValueError("development is pilot only")
        policy = [48, 9, 12, 12, 0, 5]
        prefix = "history-pilot"
    else:
        path = o / "history-lock.json"
        if digest(path) != args.sha:
            raise ValueError("changed historical choice")
        choice = json.loads(path.read_bytes())
        policy = choice["primary"]
        if files != choice["reference"] or list(map(list, SETTINGS)) != choice["settings"]:
            raise ValueError("changed reference or weights")
        prefix = "history"
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    chosen.update(delivery(data, reference, policy))
    audit(
        args,
        o / f"{prefix}{j}",
        {"primary": policy},
        chosen,
        regular,
        [r for part in data for r in part],
        offsets,
        panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sha")
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(48))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

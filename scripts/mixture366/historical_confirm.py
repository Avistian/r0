"""Reapply one frozen ranking on unused source banks, including refusals."""

import argparse
import json
from pathlib import Path

import concentrated
import exposure
import single
import stratified
from confirm import digest
from dense import inventory
from historical import SETTINGS, options
from historical_grid import prior
from joint_validation import checked
from numeric_validation import packet, select
from report import TASKS
from shape_confirm import audit, result_directory


def delivery(data, reference, policy, *, small=False, shifted=False, focus=False):
    variant = concentrated if focus else exposure if shifted else single
    key = tuple(policy[:-2])
    result = []
    for task, label in zip(TASKS, policy[-2:], strict=True):
        candidate = (variant.options if small or shifted else options)(
            data, reference, task, [key], [label]
        ).get((*key, label))
        if not candidate:
            return {}
        result.extend(candidate)
    return dict(primary=sorted(result, key=lambda r: r["address"]))


def run(args):
    o, w, j = args.out, args.numeric, args.block
    variant = (
        concentrated
        if args.concentrated
        else stratified
        if args.balanced
        else exposure
        if args.exposure
        else single
    )
    shifted = args.exposure or args.balanced or args.concentrated
    small = args.single or shifted
    offsets, panels, *data = (variant.inventory if small else inventory)(o, w, j)
    reference, files = prior(o, w, j, data)
    if args.locked_development and j >= 12:
        raise ValueError("reserved inventory")
    if j < 12 and not args.locked_development:
        if small or args.sha != "pilot":
            raise ValueError("development is pilot only")
        policy = [48, 9, 12, 12, 0, 5]
        prefix = "history-pilot"
    else:
        prefix = (
            "balanced"
            if args.balanced or args.concentrated
            else "exposure"
            if args.exposure
            else "single"
            if small
            else "history"
        )
        path = o / f"{prefix}-lock.json"
        if digest(path) != args.sha:
            raise ValueError("changed historical choice")
        choice = json.loads(path.read_bytes())
        policy = choice["primary"]
        if files != choice["reference"] or list(map(list, SETTINGS)) != choice["settings"]:
            raise ValueError("changed reference or weights")
    if args.concentrated:
        prefix = "concentrated"
    if args.locked_development:
        prefix += "-development"
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    chosen.update(
        delivery(data, reference, policy, small=small, shifted=shifted, focus=args.concentrated)
    )
    audit(
        args,
        result_directory(o, prefix, j),
        {"primary": policy},
        chosen,
        regular,
        [r for part in data for r in part],
        offsets,
        panels,
        budget=1200 if small else 2400,
        shifted=shifted,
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
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--single", action="store_true")
    mode.add_argument("--exposure", action="store_true")
    mode.add_argument("--concentrated", action="store_true")
    mode.add_argument("--balanced", action="store_true")
    p.add_argument("--locked-development", action="store_true")
    run(p.parse_args())

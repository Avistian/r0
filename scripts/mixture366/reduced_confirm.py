"""Reapply one eligible nine-wide policy with a disjoint synthetic training library."""

import argparse
from pathlib import Path

import concentrated
from confirm import digest
from crossfit import fit_blocks, freeze, training
from historical_confirm import delivery
from joint_validation import checked, partition
from numeric_validation import packet, select
from shape_confirm import audit


def verify_fit(choice, j, files):
    if not choice["advance"]:
        raise ValueError("not eligible for confirmation")
    expected = {
        f"bank{i}/{s}/{tag}.jsonl"
        for i in fit_blocks(j)
        for s in partition(i)[1]
        for tag in ("anchor", "baseline")
    }
    if set(files) != expected or any(choice["extended"].get(k) != h for k, h in files.items()):
        raise ValueError("incorrect training references")


def run(args):
    o, w, j = args.out, args.numeric, args.block
    choice = freeze(o, reduced=True)
    if digest(o / "reduced-lock.json") != args.sha:
        raise ValueError("changed policy")
    fit_blocks(j)
    offsets, panels, *data = concentrated.inventory(o, w, j)
    ref, files, extra = training(o, w, j, data)
    verify_fit(choice, j, extra)
    if files != choice["reference"]:
        raise ValueError("different older panels")
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    policy = choice["primary"]
    chosen.update(delivery(data, ref, policy, small=True, shifted=True, focus=True))
    dest = o / (f"reduced-development{j}" if j < 12 else f"reduced{j}")
    audit(
        args,
        dest,
        {"primary": policy},
        chosen,
        regular,
        [r for part in data for r in part],
        offsets,
        panels,
        budget=1200,
        shifted=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sha")
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int)
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

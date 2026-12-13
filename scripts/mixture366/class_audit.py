"""Measure dense wide-class support against the original pilot, with matched source budgets."""

import argparse
import json
from pathlib import Path

from allocation_decision import gates
from breadth_audit import inputs
from confirm import digest
from effective import validate
from joint_validation import checked
from numeric_validation import packet, select
from portfolio import ledger
from report import summary
from robust_report import metrics, save
from shape_confirm import audit
from shape_screen import bank, candidates
from wide_classes import schedule
from wide_score import refined

PILOT = (60, 9, 12, 12)


def verified(o, j, wide):
    folder = o / f"classes{j}"
    path = folder / "probe.jsonl"
    plan = schedule(wide)
    if json.loads((folder / "receipt.json").read_bytes()) != dict(
        source=digest(o / f"wide{j}/probe.jsonl"),
        records=digest(path),
        classes={str(i): k for i, k in plan.items()},
    ):
        raise ValueError("different wide assignment")
    rows = ledger(path)
    for r, old in zip(rows, wide, strict=True):
        if any(
            r[k] != old[k] for k in ("address", "sha256", "features", "family", "task", "operation")
        ):
            raise ValueError("different source")
        if old["address"] in plan:
            if r["requested_classes"] != plan[old["address"]]:
                raise ValueError("different class law")
        elif r != old:
            raise ValueError("changed unassigned proposal")
    return rows


def run(args):
    o, w, j = args.out, args.numeric, args.block
    offsets, panels, base, wide, shape = bank(o, w, j)
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    revised = verified(o, j, wide)
    validate(base + revised + shape)
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    policies = {"primary": PILOT}
    for key, rows in candidates(base, revised, shape):
        if key == PILOT:
            chosen["primary"] = rows
            break
    dest = o / f"strata{j}"
    comparison = {}
    prior = dict(candidates(base, wide, shape)).get(PILOT)
    if prior and "primary" in chosen:
        local = inputs(args)
        counts = summary([dict(r, delivered=False) for r in base + wide + shape])
        ids = {r["identity"] for r in prior}
        counts["delivered"] = len(ids)
        reports = [metrics(dict(native=b, prior=prior), a)["prior"] for a, b in panels]
        comparison = dict(
            prior=gates([counts], reports),
            shared_addresses=len(
                {r["address"] for r in prior} & {r["address"] for r in chosen["primary"]}
            ),
            prior_refined={
                s: refined(prior, b, local) for s, (_, b) in zip(offsets, panels, strict=True)
            },
        )
    audit(args, dest, policies, chosen, regular, base + revised + shape, offsets, panels)
    save(dest / "paired.json", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(48))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

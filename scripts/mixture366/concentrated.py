"""One fixed follow-up using the balanced recipe with denser wide strata."""

from collections import Counter

import stratified
from class_audit import verified
from core_share import role
from effective import validate
from exposure import quota
from joint_validation import checked
from portfolio import ledger
from single import options as rank
from wide_joint import WIDTHS, jobs
from width_draw import probe

SLOTS = sorted(
    [0, 12, 24, 36, 48, 96, 108, 21, 4, 8, 16, 20, 28, 32, 40, 44, 52, 56, 1, 5, 13, 17, 2, 11]
)


def priority(rows, task):
    return sorted(
        (r for r in rows if r["accepted"] and r["task"] == task and r["features"]["width"] > 64),
        key=lambda r: (r["features"]["width"] > 128, r["address"]),
    )


def load(o, j):
    if 12 <= j < 24:
        raise ValueError("outside follow-up split")
    base, original, shape = stratified.load(o, j)
    pool = verified(o, j, ledger(o / f"wide{j}/probe.jsonl"))
    wide = [pool[i] for i in SLOTS]
    plan = jobs(j)
    for pos, i in enumerate(SLOTS):
        r = wide[pos]
        if (r["address"], r["family"], r["setting"], r["width"]) != plan[i]:
            raise ValueError("changed scheduled draw")
        if r["task"] == "classification" and r["active"] > 64 and r.get("requested_classes") != 2:
            revised = probe((o / f"wide{j}", *plan[i][:3]), widths=WIDTHS, classes=2)
            if revised["sha256"] != r["sha256"] or revised["features"] != r["features"]:
                raise ValueError("different wide inputs")
            wide[pos] = dict(revised, operation="curved", requested_classes=2)
    if Counter((role(r), r["task"]) for r in wide) != Counter(
        (role(r), r["task"]) for r in original
    ):
        raise ValueError("changed proposal split")
    validate(base + wide + shape)
    return base, wide, shape


def inventory(o, w, j):
    offsets, panels, _ = checked(o / f"bank{j}", w, j)
    return offsets, panels, *load(o, j)


def options(data, prior, task, grid, labels):
    return rank(data, prior, task, grid, labels, allocation=quota, wide_priority=priority)

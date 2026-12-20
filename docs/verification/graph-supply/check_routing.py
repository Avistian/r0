"""Audit the same 7,200 long-stage inputs on either side of the arithmetic guard."""

import hashlib
import json
import sys
from pathlib import Path

from graph_supply_audit.soak import stream
from height_cost import check, write


def load(path):
    attempts = {}
    groups = {}
    grants = []
    order = []
    for r in stream(path):
        kind = r["section"]
        if kind == "update":
            gid = r["gid"]
            check(gid not in groups, "duplicate group")
            order.append(gid)
            groups[gid] = (r["input_sha256"], r["slots"], r["addresses"])
        elif kind == "attempt":
            key = (r["gid"], r["slot"], r["attempt"])
            check(key not in attempts, "duplicate attempt")
            attempts[key] = {
                k: v
                for k, v in r.items()
                if k not in ("cpu", "wall", "worker", "signal_version") and not k.endswith("_s")
            }
        elif kind == "grant":
            grants.append(r)
        elif kind == "extra-attempt":
            raise ValueError("unexpected speculative slot")
    return attempts, groups, grants, order


def compare(first, second):
    old, a, left, old_order = load(first)
    new, b, right, new_order = load(second)
    check(old.keys() == new.keys() and len(old) == 15523, "wrong attempt inventory")
    check(
        a == b and len(a) == 554 and sum(len(r[1]) for r in a.values()) == 7200,
        "prepared inputs changed",
    )
    check(left == right and len(left) == 21, "address grants changed")
    diff = [k for k in old if old[k] != new[k]]
    check(diff == [(533, 2146, 0)], "unexpected change")
    src = dict(old[diff[0]])
    dst = dict(new[diff[0]])
    check(
        src["status"] == dst["status"] == "refused" and src["address"] == 4208124130, "wrong event"
    )
    check(
        src.pop("reason") == "nonfinite routing score"
        and dst.pop("reason") == "routing error arithmetic overflow",
        "wrong refusal",
    )
    check(src == dst, "additional fields changed")
    return dict(
        tables=7200,
        grants=len(left),
        batches=len(b),
        attempts=len(old),
        changed_reasons=len(diff),
        changed_decisions=0,
        changed_tensors=0,
        identical_order=old_order == new_order,
        by_group_sha256=hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest(),
    )


if __name__ == "__main__":
    old, current, dest = map(Path, sys.argv[1:])
    row = compare(old, current)
    dest.mkdir()
    write(dest, "routing-replay", [row])
    print(row)

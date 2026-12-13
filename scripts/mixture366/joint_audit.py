"""Reconcile addressed selections and compare each treatment on paired references."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation import choose, matrix, order
from allocation_decision import gates
from breadth_audit import external, inputs
from joint_grid import indices
from joint_rank import verify
from joint_validation import BLOCKS, DEVELOPMENT, checked, lock
from numeric_validation import evidence, metrics, packet, role, save, select, statistics, validate


def recipes(o, w, j, raw):
    rows = raw["breadth"]
    orig = select(rows, packet(w))["mix-6"]
    clf = [r for r in orig if r["task"] == "classification"]
    reg = [r for r in orig if r["task"] == "regression"]
    pool = sorted(
        [r for r in rows if r["task"] == "classification" and r["accepted"]],
        key=lambda r: r["address"],
    )
    settings = json.loads((o / "clf.json").read_bytes())
    chosen = indices(pool, np.array(list(settings.values())))
    classifiers = {name: [pool[i] for i in ids] for name, ids in zip(settings, chosen, strict=True)}
    if classifiers["0"] != clf:
        raise ValueError("unmatched control")
    regs = {"base": (rows, reg)}
    for name, s in json.loads((o / "reg.json").read_bytes()).items():
        data = raw[s["plan"]]
        ok = sorted(
            [r for r in data if r["task"] == "regression" and r["accepted"]],
            key=lambda r: r["address"],
        )
        rank = order(matrix(ok, False), "relative", neighbors=s["k"])
        ids = choose([r["family"] for r in ok], rank, np.array([s["quota"]]))[0]
        regs[name] = (data, [ok[i] for i in ids])
    opts = {"control": ("0", "base")}
    if j < DEVELOPMENT:
        opts.update({"c" + k: (k, "base") for k in classifiers if k != "0"})
        opts.update({"r" + k: ("0", k) for k in regs if k != "base"})
    else:
        opts.update(lock(o))
    for name, (cn, rn) in opts.items():
        data, r = regs[rn]
        chosen = sorted(classifiers[cn] + r, key=lambda x: x["address"])
        ids = {x["identity"] for x in chosen}
        records = [dict(z, delivered=z["identity"] in ids) for z in data]
        validate(records)
        if (
            len(ids) != 1008
            or np.bincount([role(z) for z in chosen]).tolist() != [504, 96, 408]
            or sum(r["delivered"] for r in records) != 1008
        ):
            raise ValueError("wrong shares or unmatched identities")
        yield name, records, chosen


def run(args):
    j = args.block
    o = args.out
    verify(o)
    root = o / f"bank{j}"
    offsets, panels, raw = checked(root, args.numeric, j)
    dest = root / "audit"
    dest.mkdir()
    stats = {}
    inventories = {}
    for name, records, chosen in recipes(o, args.numeric, j, raw):
        counts = evidence(dest, name, records, chosen)["counts"]
        stats[name] = dict(**statistics(chosen), counts=counts)
        inventories[name] = chosen
    reports = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        report = metrics(dict(native=b, **inventories), a)
        save(dest / f"{seed}.json", report)
        reports.append(report)
    for name, row in stats.items():
        row.update(gates([row["counts"]], [r[name] for r in reports]))
    save(dest / "stats.json", stats)
    local = inputs(args)
    for seed, (a, b) in zip(offsets, panels, strict=True):
        save(dest / f"{seed}-open.json", external(inventories, a, b, *local))
    (dest / "open.done").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(BLOCKS))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

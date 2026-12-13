"""Audit the fixed shape policies, candidate 6 and native on reserved panels."""

import argparse
from pathlib import Path

import numpy as np
from allocation_audit import statistics
from allocation_decision import gates
from breadth_audit import TASKS, evidence, external, inputs
from core_share import role
from effective import validate
from extra_real import compare
from joint_real import expanded
from joint_validation import checked
from numeric_validation import packet, select
from robust_report import metrics, save
from shape_lock import lock
from shape_screen import bank, candidates
from wide_score import refined


def result_directory(root, prefix, block):
    tag = "balanced-confirm" if prefix == "balanced" else prefix
    return root / f"{tag}{block}"


def run(args):
    o, w, j = args.out, args.numeric, args.block
    decision = lock(o)
    policies = {name: decision[name] for name in ["primary", "breadth"]}
    offsets, panels, base, wide, shape = bank(o, w, j)
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    options = {k: rows for k, rows in candidates(base, wide, shape) if k in policies.values()}
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    chosen.update({name: options[key] for name, key in policies.items() if key in options})
    audit(args, o / f"confirm{j}", policies, chosen, regular, base + wide + shape, offsets, panels)


def audit(
    args, dest, policies, chosen, regular, proposed, offsets, panels, *, budget=2400, shifted=False
):
    j = args.block
    dest.mkdir()
    save(
        dest / "choices.json",
        dict(policies=policies, unavailable=sorted(set(policies) - chosen.keys())),
    )
    stats = {}
    for name, rows in chosen.items():
        pool = regular if name == "control" else proposed
        ids = {r["identity"] for r in rows}
        records = [dict(z, delivered=z["identity"] in ids) for z in pool]
        validate(records)
        shares = np.bincount([role(r) for r in rows]).tolist()
        if len(ids) != 1008 or shares != [504, 96, 408]:
            raise ValueError("invalid delivery")
        counts = evidence(dest, name, records, rows)["counts"]
        stats[name] = dict(
            counts=counts,
            shares=shares,
            **statistics(rows),
            native_median_s=float(np.median([r["seconds"] for r in records])),
            wide=sum(r["features"]["width"] > 64 for r in rows),
            narrow=sum(r["features"]["width"] < 5 for r in rows),
            masked=sum(r["features"]["missing"] > 0 for r in rows),
        )
    reports = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        report = metrics(dict(native=b, **chosen), a)
        save(dest / f"{seed}.json", report)
        reports.append(report)
    for name, row in stats.items():
        row.update(
            gates(
                [row["counts"]],
                [r[name] for r in reports],
                budget=2400 if name == "control" else budget,
                shifted=shifted and name != "control",
            )
        )
    save(dest / "stats.json", stats)
    local = inputs(args)
    tables = expanded(args.cache, args.openml)
    for seed, (a, b) in zip(offsets, panels, strict=True):
        save(dest / f"{seed}-open.json", external(chosen, a, b, *local))
        save(
            dest / f"{seed}-refined.json",
            {k: refined(v, b, local) for k, v in dict(native=b, **chosen).items()},
        )
        result = {
            t: compare(dict(anchor=a, baseline=b, best=chosen["control"], **chosen), t, tables[t])[
                "by_table"
            ]
            for t in TASKS
        }
        save(dest / f"{seed}-real20.json", result)
    (dest / "done").touch()
    print(j, [(name, row["pass"]) for name, row in stats.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12, 48))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())

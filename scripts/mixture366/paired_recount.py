"""Recount both schedules and audit interactions on the same address priorities."""

import argparse
from collections import Counter
from pathlib import Path

from direct_coverage import read, recount, selection
from effective import write_csv
from history_interactions import routed, supplement
from interaction_report import summarize
from joint_interactions import sample
from report import TASKS
from robust_report import save


def verify_shapes(rows, name):
    actual = Counter()
    for r in rows:
        i = r["address"]
        if 600000 <= i < 607680:
            actual[r["task"], "wide"] += 1
        if 650400 <= i < 658080:
            actual[r["task"], r["operation"]] += 1
    expected = ((6, 2, 1, 3), (3, 1, 2, 3)) if name == "primary" else ((6, 2, 2, 4), (3, 1, 1, 2))
    if actual != {
        (task, op): n
        for task, counts in zip(TASKS, expected, strict=True)
        for op, n in zip(("wide", "narrow", "masked", "tail"), counts, strict=True)
    }:
        raise ValueError("wrong shape reservations")


def run(o, j):
    folder = o / f"paired{j}"
    if not (folder / "done").exists():
        raise ValueError("unfinished block")
    expected = read(o / "reduced-lock.json")["primary"]
    choices = read(folder / "choices.json")
    if choices["policies"] != {"primary": [*expected, "split"], "nine": expected}:
        raise ValueError("different experiment")
    cache = {}
    summary = {}
    for name in ("primary", "nine"):
        if name in choices["unavailable"]:
            summary[name] = dict(unavailable=True)
            continue
        rows = selection(o, j, folder, name)
        verify_shapes(rows, name)
        direct = list(recount(o, j, folder, rows, name))
        write_csv(folder / f"{name}-direct.csv", direct)
        probes = []
        for r in sample(rows):
            key = r["identity"]
            i = r["address"]
            if key not in cache:
                cache[key] = (
                    supplement(o, j, r, i < 607680)
                    if 600000 <= i < 658080
                    else routed(o / f"bank{j}", r)
                )
            probes.append(dict(identity=key, address=i, task=r["task"], **cache[key]))
        if len({r["identity"] for r in probes}) != 192:
            raise ValueError("short interaction probe")
        summary[name] = dict(
            samples=probes,
            metrics={t: summarize([r for r in probes if r["task"] == t]) for t in TASKS},
        )
    save(folder / "interactions.json", summary)
    print(j, len(cache), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("block", type=int, choices=[*range(12), *range(48, 64)])
    args = p.parse_args()
    run(args.root, args.block)

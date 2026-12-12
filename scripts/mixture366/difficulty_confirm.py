"""Require repeatable classification behavior gains without losing eligibility."""

import argparse
import csv
import json
from pathlib import Path

from confirm import digest
from difficulty_draw import FRESH
from difficulty_search import OLD, compose, load
from report import LIMITS, TASKS, breadth, groups
from robust_report import metrics, save


def selection(root):
    frozen = json.loads((root / "frozen.json").read_bytes())
    if (
        frozen["ranking"] != digest(root / "ranking.csv")
        or frozen["confirmation"] != list(FRESH)
        or any(digest(root / s / "choices.jsonl") != h for s, h in frozen["hashes"].items())
    ):
        raise ValueError("changed discovery inputs")
    with (root / "ranking.csv").open() as f:
        leader = next(csv.DictReader(f))["code"]
    if frozen["leader"] != leader:
        raise ValueError("changed selection")
    return leader


def panel_for(root, prior, seed, leader):
    anchor, native, pools = load(root, prior, seed)
    names = dict.fromkeys([OLD, leader, "1111111", "2222222"])
    return anchor, dict(native=native, **{name: compose(pools, name) for name in names})


def eligible(data, leader):
    result = data[leader]
    check = result["sensitivity"]
    before = data[OLD]["sensitivity"]
    return dict(
        gates=all(v == "PASS" for v in result["checks"].values()),
        lower_tenth=all(check[t]["q10"] >= LIMITS[t] for t in TASKS),
        behavior=check["classification"]["behavior"] > before["classification"]["behavior"],
        regression=check["regression"]["behavior"] >= before["regression"]["behavior"] - 0.02,
    )


def confirm(root, prior):
    leader = selection(root)
    checks = {}
    hashes = {}
    for seed in FRESH:
        anchor, panel = panel_for(root, prior, seed, leader)
        output = metrics(panel, anchor)
        save(root / f"{seed}.json", output)
        checks[seed] = eligible(output, leader)
        hashes.update(
            {str(f.relative_to(root)): digest(f) for f in (root / str(seed)).glob("*.jsonl")}
        )
    name = leader if all(all(v.values()) for v in checks.values()) else OLD
    spans = {}
    for seed in FRESH:
        _, panel = panel_for(root, prior, seed, leader)
        rows = panel[name]
        groups({name: rows}, root / f"families-{seed}.csv", ["family", "task"])
        groups({name: rows}, root / f"shapes-{seed}.csv", ["task", "width"])
        spans[seed] = breadth([r for r in rows if r["accepted"]])
    save(
        root / "decision.json",
        dict(
            status="HOLD",
            fallback=name,
            leader=leader,
            checks=checks,
            freeze=digest(root / "frozen.json"),
            prior=digest(prior / "review/decision.json"),
            hashes=hashes,
            breadth=spans,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    args = p.parse_args()
    confirm(args.root, args.prior)

"""Measure incremental synthetic coverage from the original catalogue before fresh testing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from behavior import PROBES
from catalog import validate
from confirm import digest
from report import KEYS, TASKS, cost, summary
from scipy.spatial import cKDTree

SIZES = (6, 12, 18, 24, 48)


def ledger(path):
    return list(map(json.loads, path.read_text().splitlines()))


def extra(anchor, base, groups, task, behavior):
    def matrix(rows):
        selected = [r for r in rows if r["accepted"] and r["task"] == task]
        if behavior:
            return np.clip([[r["scores"][k] for k in PROBES] for r in selected], -1, 1)
        return np.array([[r["features"][k] for k in KEYS] for r in selected])

    a = matrix(anchor)
    scale = np.maximum(
        a.std(0), [0.01] * 4 if behavior else [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001]
    )
    a = a / scale
    radius = cKDTree(a).query(a, k=4)[0][:, 3]
    b = matrix(base)
    # Anchor weighting and common size are fixed before evaluating any family additions.
    b = b[np.random.default_rng(366).permutation(len(b))[: len(a)]]
    missed = cKDTree(b / scale).query(a)[0] > radius
    out = {}
    for name, rows in groups.items():
        x = matrix(rows)
        hits = (
            missed & (cKDTree(x / scale).query(a)[0] <= radius)
            if len(x)
            else np.zeros(len(a), bool)
        )
        out[name] = {(task, i) for i in np.flatnonzero(hits)}
    return out


def select(root, old, prior, recipe):
    panel = ledger(root / "discovery48.jsonl")
    validate(panel, 366)
    original = ledger(old / "control.jsonl")
    if len(original) != len(panel) or any(
        r["family"] != o["family"]
        or r.get("source") != o.get("source")
        or r["address"] != o["address"]
        for r, o in zip(panel, original, strict=True)
    ):
        raise ValueError("unmatched control")
    base = ledger(prior / "diverse.jsonl")
    anchor = ledger(prior / "anchor.jsonl")
    names = sorted({r["family"] for r in panel})
    groups = {n: [r for r in panel if r["family"] == n] for n in names}
    metrics = {n: summary(g) for n, g in groups.items()}
    gains = []
    for behavior in (False, True):
        union = {n: set() for n in names}
        for task in TASKS:
            hit = extra(anchor, base, groups, task, behavior)
            for n in names:
                union[n].update(hit[n])
        gains.append(union)
    hits, patterns = gains
    seen = set()
    seen_patterns = set()
    ranking = []
    while len(ranking) < len(names):

        def value(n, seen=seen, seen_patterns=seen_patterns):
            s = metrics[n]
            # Reward previously uncovered regimes and passing labels. Keep failed draws
            # in the requested denominator. The penalty uses total seconds including waste.
            return (
                len(patterns[n] - seen_patterns)
                + len(hits[n] - seen)
                + 4 * s["accepted"] / 24
                + 3 * s["clf_pass"] / 16
                - 6 * s["weak"] / 16
                - s["failures"]
                - np.log1p(sum(map(cost, groups[n])) / 24)
            )

        best = max((n for n in names if n not in ranking), key=value)
        ranking.append(best)
        seen.update(hits[best])
        seen_patterns.update(patterns[best])
    records = []
    for i, name in enumerate(ranking, 1):
        previous = summary([r for r in original if r["family"] == name])
        m = metrics[name]
        records.append(
            dict(
                rank=i,
                family=name,
                requested=24,
                failed=m["failures"],
                accepted=m["accepted"],
                old_pass=previous["clf_pass"],
                new_pass=m["clf_pass"],
                old_weak=previous["weak"],
                new_weak=m["weak"],
                clf_scored=m["clf"],
                feature_hits=len(hits[name]),
                behavior_hits=len(patterns[name]),
                worker_s=m["worker_s"],
            )
        )
    with (root / "rank.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    plan = dict(
        incumbent_sha256=digest(recipe),
        ranked=ranking,
        percentages=SIZES,
        discovery_sha256=digest(root / "discovery48.jsonl"),
        base_sha256=digest(prior / "diverse.jsonl"),
        anchor_sha256=digest(prior / "anchor.jsonl"),
        seed=36640,
        offset=7200,
        slot_seed=36641,
    )
    (root / "portfolio.json").write_text(json.dumps(plan, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("recipe", type=Path)
    args = parser.parse_args()
    select(args.root, args.old, args.prior, args.recipe)

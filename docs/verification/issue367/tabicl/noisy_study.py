"""Audit paired noisy tasks, label and column invariance on both seeds."""

import argparse
from pathlib import Path

import numpy as np
from context_study import SEEDS, read
from encoding_study import bootstrap, save
from mixture367 import tabicl_stress as stress
from mixture367.mixture_schedule import digest
from mixture367.tabicl_panel import relative_skill

KEYS = ("task", "family", "draw", "identity", "short_constant", "long_constant")


def verify(report, anchor, fingerprint):
    rows = report["rows"]
    if (
        report["fingerprint"] != fingerprint
        or report["version"] != stress.VERSION
        or not report["diagnostic_only"]
        or report["scores"] != stress.summarize(rows)
        or report["panel_sha256"] != digest([r["identity"] for r in rows])
        or any(a[k] != b[k] for a, b in zip(rows, anchor["rows"], strict=True) for k in KEYS)
    ):
        raise ValueError("unmatched or invalid noisy report")
    return [r for r in rows if r["family"] in stress.SIGNAL]


def paired(rows, start, end):
    comparisons = {}
    for field in ("short", "long"):

        def values(name, field=field):
            return np.array(
                [
                    [relative_skill(r[field], r[field + "_constant"]) for r in rows[name][letter]]
                    for letter in SEEDS
                ]
            )

        delta = values(end) - values(start)
        comparisons[field] = bootstrap(rows[start]["a"], delta, "stress")
    return comparisons


def analyze(root, source, names):
    steps = source["steps"]
    anchor = read(root / "tree-stress.json")
    tree = verify(anchor, anchor, "boosted_tree")
    results = {"tree": anchor["scores"]}
    rows = {"tree": dict.fromkeys(SEEDS, tree)}
    symmetries = {}
    differences = {}
    for name in names:
        rows[name] = {}
        for letter in SEEDS:
            label = f"{name}-{letter}"
            full = f"{name}{'' if steps == 896 else steps}-{letter}"
            fingerprint = source["results"][label]["weights"]
            stress_result = read(root / f"{full}-stress.json")
            rows[name][letter] = verify(stress_result, anchor, fingerprint)
            results[label] = stress_result["scores"]
            symmetry = read(root / f"{full}-symmetry.json")
            if symmetry["fingerprint"] != fingerprint or symmetry["counts"] != dict(
                binary=5, multiclass=33, regression=26
            ):
                raise ValueError("invalid permutation score")
            symmetries[label] = symmetry["results"]
        for start in ("tree", *names[: names.index(name)]):
            differences[f"{start}_to_{name}"] = paired(rows, start, name)
    return dict(
        diagnostic_only=True,
        version=stress.VERSION,
        panel_sha256=anchor["panel_sha256"],
        steps=steps,
        signals=len(tree),
        null=len(anchor["rows"]) - len(tree),
        results=results,
        validation_symmetry=symmetries,
        comparisons=differences,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.root, read(args.study), args.names))

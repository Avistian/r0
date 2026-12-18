"""Paired mechanism checks with the 10k control, released weights and a boosted tree."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest
from context_study import read
from encoding_study import bootstrap, save
from mixture367 import tabicl_stress as stress
from paper_learning import SEEDS
from paper_panels import linked, measure, summary
from screen_readiness import weights

DOC = Path(__file__).parent


def strata(rows):
    """Match the four synthetic widths in each class-balance regime."""
    expected = [k for k in stress.schedule() if k[1] in stress.SIGNAL]
    if [(r["task"], r["family"], r["draw"]) for r in rows] != expected or (
        stress.WIDTHS[:4] != stress.WIDTHS[4:]
    ):
        raise ValueError("incomplete or different signal rows")
    result = {}
    for task in ("binary", "multiclass"):
        result[task] = {}
        for regime, skew in (("balanced", False), ("skewed", True)):
            group = [r for r in rows if r["task"] == task and (r["draw"] >= 4) == skew]
            result[task][regime] = {
                k: float(measure(group, k, f"{k}_constant").mean()) for k in ("short", "long")
            }
    return result


def compare(root, part):
    noisy = part == "stress"
    readiness = read(DOC / "readiness-10000.json")
    pins = read(DOC / "retention-study.json")["reports"]
    anchor = None
    labels = {"released": ("released", pins["released"]["fingerprint"])}
    if noisy:
        labels["tree"] = ("tree", "boosted_tree")
        anchor = read(root / "tree-stress.json")
    for letter in SEEDS:
        name = f"paper-v2-10000-{letter}"
        fingerprint, _ = weights(root, name, 10000, letter)
        if fingerprint != pins[letter]["fingerprint"]:
            raise ValueError("different control weights")
        labels[letter] = (name, fingerprint)
    scores = {}
    hashes = {}
    series = {}
    for label, (tag, fingerprint) in labels.items():
        path = root / f"{tag}-{part}.json"
        data = read(path)
        key = digest(path)
        if label == "released" and data.get("released_through_r0") is not True:
            raise ValueError("missing released model attribution")
        if not noisy and label in SEEDS and readiness["reports"][tag]["panel"] != key:
            raise ValueError("different mechanism panel predictions")
        if anchor is None:
            anchor = data
        rows = linked(data, fingerprint, part, anchor)
        scores[label] = summary(data, rows, part)
        hashes[label] = key
        series[label] = rows
        if noisy:
            scores[label] = dict(scores[label], class_balance=strata(rows))
        else:
            scores[label]["shuffled"] = float(measure(rows, "shuffled").mean())
            # Recheck the 48 exact predictions also used in the category capacity analysis.
            file = root / f"retention-{label}.json"
            if digest(file) != pins[label]["sha256"]:
                raise ValueError("lookup audit changed")
            subset = [r for r in rows if r["family"] in ("lookup-8", "lookup-320")]
            for old, row in zip(read(file)["rows"], subset, strict=True):
                value = measure([row], "loss")[0]
                if (
                    old["identity"] != row["identity"]
                    or abs(value - old["scores"]["original_32"]) > 1e-8
                ):
                    raise ValueError("lookup replay changed")

    def values(label, field):
        baseline = f"{field}_constant" if noisy else "constant"
        if label == "fresh":
            return np.stack([measure(series[letter], field, baseline) for letter in SEEDS])
        return measure(series[label], field, baseline)

    deltas = {}
    for reference in ("released", "tree") if noisy else ("released",):
        for field in ("short", "long") if noisy else ("loss",):
            difference = values("fresh", field) - values(reference, field)
            deltas[f"{field}_vs_{reference}"] = bootstrap(series["a"], difference, part)
    if noisy:
        delta = values("fresh", "long") - values("fresh", "short")
        deltas["more_context"] = bootstrap(series["a"], delta, part)
    return dict(
        split="independent synthetic",
        diagnostic_only=True,
        seeds=list(SEEDS.values()),
        panel_sha256=anchor["panel_sha256"],
        reports=hashes,
        tables=len(series["a"]),
        null_tables=len(anchor["rows"]) - len(series["a"]),
        scores=scores,
        fresh_differences=deltas,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--part", choices=["panel", "stress"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, args.part))

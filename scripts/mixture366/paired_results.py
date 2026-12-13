"""Bind a paired result to the frozen rule and report block-level differences."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from confirm import digest
from effective import write_csv
from paired_report import csv_rows
from paired_shapes import SHA, split
from robust_report import save
from shape_decision import read, verdict
from upstream import ARCHIVE, PIN

FIELDS = (
    "clf_local",
    "reg_local",
    "california",
    "house",
    "CC18_classification",
    "TabArena_classification",
    "TabArena_regression",
    "OpenML_classification",
    "OpenML_regression",
    "BeyondArena_classification",
    "BeyondArena_regression",
)


def paired_differences(left, right, field):
    def index(rows):
        result = {(int(r["block"]), int(r["seed"])): float(r[field]) for r in rows}
        if len(result) != len(rows):
            raise ValueError("unpaired duplicate")
        return result

    a, b = index(left), index(right)
    if a.keys() != b.keys() or not a:
        raise ValueError("unpaired evidence")
    groups = {}
    for key in sorted(a):
        groups.setdefault(key[0], []).append(a[key] - b[key])
    if any(len(v) != 2 for v in groups.values()):
        raise ValueError("unpaired inventory")
    return [mean(v) for v in groups.values()]


def differences(folder):
    result = []
    left = csv_rows(folder / "primary-panels.csv")
    if len(left) != 32:
        raise ValueError("unfinished comparison")
    samples = np.random.default_rng(38471).integers(0, 16, size=(20000, 16))
    for k in ("native", "nine", "control"):
        right = csv_rows(folder / f"{k}-panels.csv")
        for field in FIELDS:
            ds = np.array(paired_differences(left, right, field))
            low, high = np.quantile(ds[samples].mean(axis=1), [0.025, 0.975])
            result.append(
                dict(
                    against=k,
                    field=field,
                    mean=round(float(ds.mean()), 7),
                    wins=int((ds > 0).sum()),
                    ties=int((ds == 0).sum()),
                    losses=int((ds < 0).sum()),
                    low=round(float(low), 7),
                    high=round(float(high), 7),
                )
            )
    return result


def run(o, folder):
    if digest(o / "reduced-lock.json") != SHA:
        raise ValueError("different ranking lock")
    policy = read(o / "reduced-lock.json")["primary"]
    for path, sha in read(folder / "sources.json").items():
        if digest(o / path) != sha:
            raise ValueError("changed paired input")
    decisions = read(o / "paired-decision-63.json")
    interim = read(o / "paired-decision-50.json")
    if decisions["original_lock"] != SHA or decisions["distinct_sources"] != 64 * 7440:
        raise ValueError("wrong source population")
    result = {}
    for name in ("primary", "nine"):
        trial = decisions[name]
        if trial["six_reference"] != interim[name]["six_reference"]:
            raise ValueError("early decision drift")
        result[name] = {}
        for key, n in (("six_reference", 6), ("full", 32)):
            d = trial[key]
            if [r["seed"] for r in d["panels"]] != list(
                range(38160, 38160 + 10 * n, 10)
            ) or verdict(d["checks"]) != d["decision"]:
                raise ValueError("unmatched decision")
            result[name][key] = {k: d[k] for k in ("decision", "checks", "mean_delta", "missing")}
    files = {
        f.name: digest(f)
        for f in (
            o / "paired-decision-50.json",
            o / "paired-decision-63.json",
            folder / "sources.json",
        )
    }
    save(folder / "decisions.json", dict(files=files, results=result))
    write_csv(folder / "differences.csv", differences(folder))
    scripts = Path(__file__).parent
    save(
        folder / "recipe.json",
        dict(
            scope="offline CPU candidate",
            upstream=PIN,
            archive_sha256=ARCHIVE,
            ranking_lock=SHA,
            policy=[*policy, "split"],
            inputs="pinned upstream",
            rows=1024,
            context=614,
            proposals=dict(classification=824, regression=376),
            deliveries=dict(classification=654, regression=354),
            responses=dict(unchanged=504, graph_augmented=96, other=408),
            reservations={
                task: dict(
                    zip(
                        ("wide", "narrow", "masked", "skewed"),
                        split(tuple(policy[:-2]), i),
                        strict=True,
                    )
                )
                for i, task in enumerate(("classification", "regression"))
            },
            scripts={
                f"{k}.py": digest(scripts / f"{k}.py")
                for k in (
                    "paired_shapes",
                    "crossfit",
                    "single",
                    "historical",
                    "stratified",
                    "concentrated",
                    "routed_draw",
                    "shape_joint",
                    "wide_joint",
                    "robust_draws",
                    "shape_decision",
                )
            },
            blocks=list(range(48, 64)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    run(args.root, args.report)

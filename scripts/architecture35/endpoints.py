"""Paired changes on the locked 48 development datasets and measured review costs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from graph_supply import fixed_probe, review_rules

from . import audit, continuation, duration, evidence, rank, train, watch


def sensitivity(tasks, changes):
    """Omit one dataset at a time while preserving each task's one-third share."""
    tasks = np.asarray(tasks)
    if changes.shape != (2, 48) or not np.isfinite(changes).all():
        raise ValueError("unpaired sensitivity data")
    keep = np.arange(48)
    overall = fmean(float(changes[:, tasks == key].mean()) for key in rank.TASKS)
    influence = []
    for i in keep:
        other = fmean(float(changes[:, (tasks == key) & (keep != i)].mean()) for key in rank.TASKS)
        influence.append(dict(number=int(i + 1), task=str(tasks[i]), after_omission=other))
    ordered = sorted(influence, key=lambda x: x["after_omission"])
    return dict(
        lowest=ordered[0],
        highest=ordered[-1],
        reversals=sum(overall * r["after_omission"] < 0 for r in influence),
    )


def compare(root):
    """Opening, release and safety checks run before reading the paired endpoint."""
    parent = root / "medium"
    final = root / "extended"
    evidence.replay(parent)
    _, decision = evidence.replay(final)
    rows, at10 = evidence.read_errors(parent / "errors-10000.csv", profile="medium")
    historical = duration.references(root.parent / "issue367/tabicl", rows)
    _, at12 = evidence.read_errors(final / "errors-2500.csv", profile="medium")
    _, at15 = evidence.read_errors(final / "errors-5000.csv", profile="medium")
    tasks = [r["task"] for r in rows]

    def change(array):
        effect = rank.estimate(tasks, array, profile="medium", extend=True)
        return {
            key: effect[key]
            for key in (
                "overall",
                "by_task",
                "per_seed",
                "ci95",
                "wins_both",
                "opposite_datasets",
            )
        }

    out = {}
    for arm in train.RETAINED:
        delta = at15[arm] - at15[rank.CONTROL]
        effect = rank.estimate(tasks, delta, profile="medium", extend=True)
        if effect != decision["cells"][arm]["vs_control"]:
            raise ValueError("different paired endpoint")
        out[arm] = dict(
            gain=change(at15[arm] - at10[arm]),
            first_half_gain=change(at12[arm] - at10[arm]),
            second_half_gain=change(at15[arm] - at12[arm]),
            change_in_lead=change(delta - (at10[arm] - at10[rank.CONTROL])),
            influence=sensitivity(tasks, delta),
            vs_released=change(at15[arm] - historical["released"]),
            vs_paper_10k=change(at15[arm] - historical["paper-10000"]),
        )
    return out


def checks(folder):
    """Include the opening pass in the time spent, and keep local CPU time separate."""
    gates = watch.preflight(endpoint=folder)
    reports = watch.read(folder / f"fast-{watch.END}.json")
    with (folder / "training.csv").open() as stream:
        training = list(csv.DictReader(stream))
    result = []
    for booked, receipt, gate in zip(training, reports, gates, strict=True):
        arm, seed = booked["arm"], int(booked["seed"])
        if (arm, seed) != (receipt["arm"], receipt["seed"]):
            raise ValueError("different review order")
        probes = watch.read(folder / f"probes-{arm}-{seed}.json")
        recipe = train.Recipe(arm, seed, "medium", continuation.STEPS, "muon", extend=True)
        audit.probe_history(recipe, probes)
        worker = float(booked["worker_s"])
        train_s = float(booked["train_s"])
        measured = sum(r["seconds"] for r in probes)
        if not 0 < train_s < train_s + measured <= worker:
            raise ValueError("overlapping or invalid probe clock")
        checks = [
            dict(step=continuation.PARENT_STEPS + r["step"], tasks=r["alerts"])
            for r in probes
            if r["alerts"]
        ]
        fast = receipt["fast"]
        review_rules.validate(fast, "fast")
        result.append(
            dict(
                arm=arm,
                seed=seed,
                checks=len(probes),
                synthetic_s=measured,
                fraction_of_worker=measured / worker,
                additional_vs_updates=measured / train_s,
                alerts=checks,
                fast_cpu_s=fast["seconds"],
                fast_loss=fast["loss"],
                baseline=probes[0]["scores"],
                final=probes[-1]["scores"],
                longest={
                    r["task"]: r["skill"]
                    for r in probes[-1]["buckets"]
                    if r["rows"] == max(fixed_probe.COUNTS)
                },
                decision=gate,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = dict(contrast=compare(args.root), monitoring=checks(args.root / "extended"))
    if args.out:
        watch.write(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

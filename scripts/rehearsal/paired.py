"""Audit changes in 4096-label development loss using local, paired dataset resamples.

This diagnostic is excluded from paid workers. Neither training nor selection reads it.
"""

import argparse
import csv
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from graph_supply import dev_panel, dev_worker, on_track, review_rules

from . import curve

ANCHORS = (0, 50000, 650000, 890000, 981200, 997600, 1000000)
REPEATS = 10000
SEED = 3678001


def index(rows):
    """Treat the two observations on one dataset as a single unit."""
    losses = defaultdict(dict)
    splits = {}
    seen = set()
    for r in rows:
        number, task, k = r["number"], r["task"], r["split"]
        loss = r["relative_loss"]
        if (
            task not in review_rules.TASKS
            or k not in review_rules.SPLITS
            or (number, k) in splits
            or r["identity"] in seen
            or not 0 <= loss < math.inf
        ):
            raise ValueError("invalid or duplicate split")
        seen.add(r["identity"])
        splits[number, k] = (task, r["identity"])
        losses[task, number][k] = loss
    if any(set(group) != set(review_rules.SPLITS) for group in losses.values()):
        raise ValueError("unpaired development splits")
    return splits, {key: fmean(v.values()) for key, v in losses.items()}


def contrast(before, after):
    """Compare later minus earlier, preserving both the pairing and task sizes."""
    a, left = index(before)
    b, right = index(after)
    if a != b:
        raise ValueError("different development splits")
    rng = np.random.default_rng(SEED)
    groups = []
    draws = []
    records = []

    def result(task, changes, values, estimate):
        lower, upper = np.quantile(values, [0.025, 0.975])
        return dict(
            task=task,
            datasets=len(changes),
            better=int(np.sum(changes < 0)),
            tied=int(np.sum(changes == 0)),
            worse=int(np.sum(changes > 0)),
            delta=float(estimate),
            lower=float(lower),
            upper=float(upper),
        )

    for task in review_rules.TASKS:
        keys = sorted(key for key in left if key[0] == task)
        if not keys:
            raise ValueError("missing development task")
        delta = np.array([right[key] - left[key] for key in keys])
        sampled = rng.choice(delta, (REPEATS, len(delta)), replace=True).mean(axis=1)
        groups.append(delta)
        draws.append(sampled)
        records.append(result(task, delta, sampled, delta.mean()))
    avg = fmean(r["delta"] for r in records)
    records.append(result("macro", np.concatenate(groups), np.mean(draws, axis=0), avg))
    return records


def check_fields(expected, actual):
    if set(expected) != set(actual) or any(
        set(metrics) != set(actual[task])
        or any(
            not math.isclose(value, actual[task][k], rel_tol=1e-6, abs_tol=1e-7)
            for k, value in metrics.items()
        )
        for task, metrics in expected.items()
    ):
        raise ValueError("failed to reproduce the frozen development scores")


def capture(root, tables, point):
    """Reconstruct split losses with the original evaluator. Keep them on the local host."""
    total = point["tables"]
    folder = curve.location(root, point["stage"], point["stage_tables"])
    sha = point["snapshot_sha256"]
    cache = root / "paired" / f"{total:07}.json"
    record = json.loads((folder / "A.json").read_bytes())
    if record["sha256"] != sha or record["weights"] != point["weights_sha256"]:
        raise ValueError("development anchor changed")
    review_rules.validate(record["scores"], "A")
    if cache.exists():
        saved = json.loads(cache.read_bytes())
        if saved["sha256"] != sha or saved["tables"] != total:
            raise ValueError("wrong paired development anchor")
        rows = saved["rows"]
    elif (folder / "split-scores.json").is_file():
        from .scorecard import details

        rows = details(folder, sha)
    else:
        if not tables:
            raise ValueError("missing local development scores")
        heads = dev_worker.restore(folder / "init.pt", sha)

        def emit(**kw):
            print(f"tables={total}", *(f"{k}={v}" for k, v in kw.items()), flush=True)

        rows = dev_panel.evaluate(tables, heads, "A", emit=emit)["rows"]
    rebuilt = dev_panel.summarize(rows, "A")
    check_fields(record["scores"]["by_task"], rebuilt["by_task"])
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        on_track._commit(cache, dict(tables=total, sha256=sha, rows=rows))
    return rows


def compare(points, samples):
    """Report consecutive anchors and both full-run and long-stage changes."""
    windows = list(zip(ANCHORS[:-1], ANCHORS[1:], strict=True))
    for start, end in [*windows, (981200, 1000000), (0, 1000000)]:
        changes = contrast(samples[start], samples[end])
        measured = points[end]["relative_loss"] - points[start]["relative_loss"]
        if not math.isclose(changes[-1]["delta"], measured, abs_tol=2e-6):
            raise ValueError("paired results differ from the monitoring curve")
        for r in changes:
            yield dict(start=start, end=end, **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--at", nargs="+", type=int, choices=ANCHORS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.at is not None and args.out:
        parser.error("the paired report requires all anchors")
    torch.set_num_threads(args.threads)
    root = args.root
    # The validated curve export checks weights and snapshot receipts independently.
    with tempfile.TemporaryDirectory() as work:
        records = curve.export(root, Path(work) / "curve.csv", complete=bool(args.out))
    points = {p["tables"]: p for p in records}
    inputs = {}
    for total in args.at or ANCHORS:
        inputs[total] = capture(root, args.tables, points[total])
        print(f"verified={total} splits={len(inputs[total])}", flush=True)
    if args.out:
        rows = list(compare(points, inputs))
        with args.out.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

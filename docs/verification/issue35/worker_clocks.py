"""Audit timing on the frozen continuation, separately from the shape survey."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def extract(root):
    """Export only optimizer counters, without provider identifiers or predictions."""
    from architecture35 import audit, continuation, train

    for arm, seed in continuation.PARENTS:
        recipe = train.Recipe(arm, seed, "medium", continuation.STEPS, "muon", extend=True)
        for folder in sorted((root / "cloud").glob(f"medium-muon-{arm}-{seed}-*")):
            if not (folder / "result.json").exists():
                continue
            reservation, _, events = audit.receipt(folder, allow_partial=True)
            packet = reservation["packet"]
            if packet["recipe"] != recipe.record():
                raise ValueError("unexpected optimizer source")
            for event in events:
                if event["stage"] != "training":
                    continue
                keys = ("step", "updates", "seconds", "forward_flops", "peak_gib")
                yield dict(arm=arm, seed=seed, **{k: event[k] for k in keys})


def summarize(rows, training):
    """Include cold start in totals. Measure variability on full windows after update 100."""
    windows = defaultdict(list)
    for row in rows:
        windows[row["arm"], int(row["seed"])].append(row)
    result = []
    for run in training:
        arm, seed = run["arm"], int(run["seed"])
        cell = windows.pop((arm, seed), [])
        start = 0
        warm, clock, flops = [], 0.0, 0
        for row in cell:
            n, elapsed = int(row["updates"]), float(row["seconds"])
            if int(row["step"]) != start + n or not 1 <= n <= 100 or not 0 < elapsed < math.inf:
                raise ValueError("missing or invalid update interval")
            if not start and n != 2:
                raise ValueError("unexpected opening window")
            if start >= 100 and n == 100:
                warm.append(elapsed / n)
            clock += elapsed
            flops += int(row["forward_flops"])
            start += n
        if (
            start != int(run["steps"])
            or start != 5000
            or not math.isclose(clock, float(run["train_s"]), rel_tol=1e-12)
            or not warm
            or flops != int(run["forward_flops"])
            or not math.isclose(3 * flops / clock / 312e12, float(run["mfu"]), rel_tol=1e-12)
            or max(float(r["peak_gib"]) for r in cell) != float(run["peak_gib"])
        ):
            raise ValueError("inconsistent compute log")
        result.append(
            dict(
                arm=arm,
                seed=seed,
                first_two_s=float(cell[0]["seconds"]),
                windows=len(warm),
                median_ms=1000 * median(warm),
                min_ms=1000 * min(warm),
                max_ms=1000 * max(warm),
                active_tables_s=int(run["views"]) / clock,
                worker_tables_s=int(run["views"]) / float(run["worker_s"]),
            )
        )
    if windows or len(result) != 6:
        raise ValueError("incomplete or additional model run")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    cli.add_argument("--root", type=Path, help="extract windows from private worker evidence")
    args = cli.parse_args()
    clocks = {s: args.release / f"intervals-{s}.csv" for s in (36701, 36702)}
    trained = load(args.release / "training.csv")
    if args.root:
        from architecture35 import evidence

        details = list(extract(args.root))
        summarize(details, trained)
        for seed, path in clocks.items():
            evidence.write_csv(path, [r for r in details if r["seed"] == seed])
    windows = []
    for seed, path in clocks.items():
        rows = load(path)
        if any(int(r["seed"]) != seed for r in rows):
            raise ValueError("unmatched interval seed")
        windows.extend(rows)
    print(json.dumps(summarize(windows, trained), allow_nan=False, indent=2))
